"""Regression checks for subject isolation and learned preprocessing in inner CV."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

import core_pipeline as core


def grouped_data():
    rng = np.random.default_rng(17)
    subjects = np.repeat(np.arange(6), 4)
    y = np.tile([0, 0, 1, 1], 6)
    x = rng.normal(size=(24, 5)) + subjects[:, None] * 0.3
    x[:, 0] += y * 1.2
    frame = pd.DataFrame(x, columns=[f"f{i}_HR" for i in range(5)])
    frame["duplicate_HR"] = frame["f0_HR"] * 2
    frame["constant_HR"] = 7.0
    return frame, y, subjects


def test_every_inner_and_outer_fit_uses_only_its_training_rows(monkeypatch):
    X, y, groups = grouped_data()
    observed = []
    original = core.FoldPreprocessor.fit

    def audited_fit(self, fit_X, fit_y):
        ids = fit_X.index.to_numpy()
        np.testing.assert_array_equal(fit_y, y[ids])
        result = original(self, fit_X, fit_y)
        np.testing.assert_allclose(self.scaler_.mean_, fit_X.mean().to_numpy())
        # Independently rebuild all learned filters on precisely these rows.
        scaled = StandardScaler().fit_transform(fit_X.to_numpy())
        variance = VarianceThreshold().fit(scaled)
        varying = variance.transform(scaled)
        names = fit_X.columns.to_numpy()[variance.get_support()]
        keep, reduced_names = core.fit_correlation_filter(varying, names, 0.95)
        selector = SelectKBest(f_classif, k=min(3, len(reduced_names)))
        selector.fit(varying[:, keep], fit_y)
        np.testing.assert_array_equal(
            self.selected_features_, reduced_names[selector.get_support()]
        )
        observed.append(frozenset(ids))
        return result

    monkeypatch.setattr(core.FoldPreprocessor, "fit", audited_fit)
    expected = Counter()
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        assert not set(groups[train]) & set(groups[test])
        inner = GroupKFold(n_splits=3)
        for itrain, ivalid in inner.split(X.iloc[train], y[train], groups[train]):
            assert not set(groups[train[itrain]]) & set(groups[train[ivalid]])
            assert not set(train[itrain]) & set(test)
            expected[frozenset(train[itrain])] += len(core.PARAM_GRIDS["logreg"]["C"])
        expected[frozenset(train)] += 1  # winning pipeline's outer refit
    df = X.assign(Subject=groups, **{"Stress Stage": y})
    result = core.run_loso_experiment(
        df, k=3, models=["logreg"], n_inner_splits=3, n_jobs=1
    )
    assert Counter(observed) == expected
    assert len(result.predictions_df) == len(df)
    assert not result.predictions_df.duplicated(["model", "row_id"]).any()
    for (fold, split), rows in result.inner_cv_df.groupby(["fold", "inner_split"]):
        train = set(rows.loc[rows.role == "train", "subject"])
        valid = set(rows.loc[rows.role == "validation", "subject"])
        heldout = set(rows.heldout_subject)
        assert not train & valid
        assert not (train | valid) & heldout
    assert len(result.tuning_df) == 6 * 3
    assert result.tuning_df.best_inner_score.notna().all()


def test_selector_caps_k_and_preserves_feature_names_and_order():
    X = pd.DataFrame({"signal_HR": [0, 1, 2, 3, 4, 5],
                      "copy_HR": [0, 2, 4, 6, 8, 10], "constant_HR": [7] * 6})
    fitted = clone(core.FoldPreprocessor(k=10)).fit(X, [0, 0, 0, 1, 1, 1])
    assert fitted.transform(X).shape == (6, 1)
    assert fitted.get_feature_names_out().tolist() == ["signal_HR"]
    with pytest.raises(ValueError, match="names and order"):
        fitted.transform(X[X.columns[::-1]])


def test_validation_transform_cannot_change_fitted_parameters():
    X, y, _ = grouped_data()
    fitted = core.FoldPreprocessor(k=3).fit(X.iloc[:16], y[:16])
    means = fitted.scaler_.mean_.copy()
    features = fitted.get_feature_names_out()
    fitted.transform(X.iloc[16:] * 10000)
    np.testing.assert_array_equal(fitted.scaler_.mean_, means)
    np.testing.assert_array_equal(fitted.get_feature_names_out(), features)


def test_repeated_grouped_tuning_is_deterministic():
    X, y, groups = grouped_data()
    first = core.tune_model("logreg", X, y, groups, n_inner_splits=3, k=3)
    second = core.tune_model("logreg", X, y, groups, n_inner_splits=3, k=3)
    assert first.best_params_ == second.best_params_
    assert first.best_inner_score_ == second.best_inner_score_
    np.testing.assert_array_equal(first.predict(X), second.predict(X))


def test_fixed_models_still_fit_the_complete_preprocessing_pipeline():
    X, y, groups = grouped_data()
    fitted = core.tune_model("logreg", X, y, groups, k=3, tune=False)
    assert fitted.named_steps["preprocess"].get_feature_names_out().shape == (3,)
    assert fitted.best_params_ == {}
    assert fitted.predict(X).shape == y.shape
