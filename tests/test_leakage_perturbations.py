"""Adversarial isolation tests on actual GridSearchCV/LOSO fits."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import core_pipeline as core
from test_nested_pipeline import grouped_data

def state(prep):
    return (prep.scaler_.mean_.copy(),prep.scaler_.scale_.copy(),
            prep.variance_filter_.get_support(),prep.correlation_keep_mask_.copy(),
            prep.selector_.scores_.copy(),prep.selected_features_.copy())

def assert_state(a,b):
    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)

def test_inner_validation_participant_perturbation_does_not_change_training_fits(monkeypatch):
    X,y,g=grouped_data();splits=list(GroupKFold(5).split(X,y,g))
    train,valid=splits[0];subject=g[valid][0];changed=g==subject
    records=[];fit=core.FoldPreprocessor.fit
    def record(self,xx,yy):
        result=fit(self,xx,yy)
        if set(xx.index)==set(X.index[train]):records.append(state(self))
        return result
    monkeypatch.setattr(core.FoldPreprocessor,'fit',record)
    core.tune_model('logreg',X,y,g,n_inner_splits=5,k=3)
    n=len(records);assert n==3 # one fit for each LR grid candidate, corresponding inner fold
    altered=X.copy();altered.loc[changed]=altered.loc[changed]*1e5+9e6
    labels=y.copy();labels[changed]=1-labels[changed]
    core.tune_model('logreg',altered,labels,g,n_inner_splits=5,k=3)
    assert len(records)==2*n
    for a,b in zip(records[:n],records[n:]):assert_state(a,b)

def test_outer_test_participant_cannot_influence_tuning_or_refit(monkeypatch):
    X,y,g=grouped_data();subject=g.min();heldout=g==subject
    observed=[];tune=core.tune_model
    def audited(name,xx,yy,gg,**kwargs):
        result=tune(name,xx,yy,gg,**kwargs)
        if subject not in gg:
            assert not set(xx.index)&set(np.flatnonzero(heldout))
            observed.append((state(result.named_steps['preprocess']),result.best_params_,
                             result.search_results_.filter(regex='test_score').to_numpy().copy()))
        return result
    monkeypatch.setattr(core,'tune_model',audited)
    frame=X.assign(Subject=g,**{'Stress Stage':y})
    core.run_loso_experiment(frame,models=['logreg'],n_inner_splits=5,k=3,n_jobs=1)
    frame.loc[heldout,X.columns]=frame.loc[heldout,X.columns]*1e5-8e6
    frame.loc[heldout,'Stress Stage']=1-frame.loc[heldout,'Stress Stage']
    core.run_loso_experiment(frame,models=['logreg'],n_inner_splits=5,k=3,n_jobs=1)
    assert len(observed)==2
    assert_state(observed[0][0],observed[1][0]);assert observed[0][1]==observed[1][1]
    np.testing.assert_array_equal(observed[0][2],observed[1][2])

def test_correlation_pruning_uses_any_earlier_column_even_if_already_dropped():
    # A–B and B–C correlate > .95; A–C does not. Ordered upper triangle drops B AND C.
    rng=np.random.default_rng(8);q,_=np.linalg.qr(rng.normal(size=(500,3)))
    a=q[:,0];b=np.cos(.25)*q[:,0]+np.sin(.25)*q[:,1]
    c=np.cos(.50)*q[:,0]+np.sin(.50)*q[:,1]
    keep,names=core.fit_correlation_filter(np.column_stack([a,b,c]),['A','B','C'])
    assert names.tolist()==['A'];assert keep.tolist()==[True,False,False]
