"""Tables and plotting data recomputed from portable prediction ledgers."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,precision_recall_fscore_support
CLASSES={'E1':[1,2,4,6],'E2':[2,4,6]}
WINS=['30s','1min','2min','3min','4min','5min']

def collect(input_dir):
    rows=[];scores=[];class_rows=[]
    for d in sorted((Path(input_dir)/'evaluations').iterdir()):
        if not (d/'predictions.csv').exists():continue
        p=pd.read_csv(d/'predictions.csv');s=pd.read_csv(d/'summary.csv').iloc[0]
        v=[];err=[]
        assert sorted(p.subject.unique())==list(range(1,21))
        for sub,g in p.groupby('subject',sort=True):
            assert sorted(g.true_code)==CLASSES[s.experiment]
            f=f1_score(g.true_code,g.predicted_code,labels=CLASSES[s.experiment],average='macro',zero_division=0)
            v.append(f);err.append(int((g.true_code!=g.predicted_code).sum()))
            scores.append(dict(configuration_id=d.name,subject=sub,macro_f1=f,errors=err[-1]))
        v=np.array(v);lo,hi=np.percentile(np.random.default_rng(0).choice(v,(1000,20)).mean(1),[2.5,97.5])
        pr,re,f1,n=precision_recall_fscore_support(p.true_code,p.predicted_code,labels=CLASSES[s.experiment],zero_division=0)
        for i,c in enumerate(CLASSES[s.experiment]):
            class_rows.append(dict(configuration_id=d.name,true_code=c,precision=pr[i],recall=re[i],f1=f1[i],support=n[i]))
        rows.append(dict(configuration_id=d.name,arm=s.arm,experiment=s.experiment,window=s.window,sensor=s.feature_group,
                         model=s.model,f1_mean=v.mean(),ci_low=lo,ci_high=hi,f1_sd=v.std(ddof=1),f1_min=v.min(),f1_max=v.max(),
                         total_errors=sum(err),participants_with_errors=sum(e>0 for e in err),n_participants=20,n_obs=len(p)))
    return pd.DataFrame(rows),pd.DataFrame(scores),pd.DataFrame(class_rows)

def generate(input_dir,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    r,s,c=collect(input_dir)
    r.to_csv(output/'model_results.csv',index=False);s.to_csv(output/'participant_scores.csv',index=False);c.to_csv(output/'class_metrics.csv',index=False)
    for name,mask in [('S1',r.arm=='main'),('S2',r.model.eq('rf') & r.window.eq('1min') & r.arm.isin(['main','restricted','acc_simple'])),
                      ('S3',r.arm.isin(['focused_modality','hr_spo2_exclusion']))]:
        r[mask].to_csv(output/f'Table_{name}.csv',index=False)
    c[c.configuration_id.str.contains('__1min__')].to_csv(output/'Table_S4.csv',index=False)
    contrasts=Path(input_dir)/'statistics/contrast_results.csv'
    if contrasts.exists():
        p=pd.read_csv(contrasts)
        p[p.family=='P1'].to_csv(output/'Table1.csv',index=False)
        p.groupby('family').agg(m=('contrast_id','size'),significant_sign=('sign_holm_le_0.05','sum'),significant_flip=('signflip_holm_le_0.05','sum')).to_csv(output/'Table_S5.csv')
        for name,frame in [('Table1',p[p.family=='P1']),('Table_S5',p.groupby('family').size().rename('n').reset_index())]:
            (output/f'{name}.tex').write_text(frame.to_latex(index=False,float_format='%.6g'))
    # Full inventory retained as CSV, including joint exclusion at all six windows.
    (output/'README.md').write_text('Tables regenerated from saved predictions. S1–S5 follow the compact six-page supplement. S6 is the separately maintained annotation audit; S7 is the frozen model-settings configuration. Table1.csv retains both exact tests and intervals.\n')
    print(f'Tables: {len(r)} evaluations -> {output}')
