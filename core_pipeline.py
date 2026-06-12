#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
core_pipeline.py
================

Core engine for the nested leave-one-subject-out (LOSO) stress-state
classification pipeline used in:

- E1: four classes (Relaxation, Physical, Cognitive, Emotional)
- E2: three classes (Physical, Cognitive, Emotional)

The analysis starts from the maximum feature set common to all six
analysis windows: 567 candidate features, consisting of 81 extracted
features for each of seven signal channels (Acc-1, Acc-2, Acc-3, EDA,
HR, SpO2, and Temp).

All data-dependent preprocessing is fitted separately inside each outer
LOSO training fold. The held-out subject is never used to determine
scaling parameters, variance filtering, correlation pruning, ANOVA
feature selection, or model hyperparameters.

This module provides
--------------------

1. Model definitions
   Logistic regression (LR), random forest (RF), support vector machine
   (SVM), XGBoost (XGB), and a majority-class Dummy baseline.

2. Modality filters
   - ``filter_modality()`` removes a specified modality.
   - ``keep_only_modality()`` retains only a specified modality.

   These support the targeted one-minute comparison among Full,
   No-ACC, and ACC-only conditions.

3. Fold-wise preprocessing and modelling
   ``run_loso_experiment()`` performs, within every outer LOSO fold:

   a. standardisation fitted on the training subjects;
   b. exact zero-variance removal fitted on the training subjects;
   c. Pearson-correlation redundancy pruning fitted on the training
      subjects;
   d. ANOVA F-score SelectKBest fitted on the training subjects;
   e. optional group-aware inner hyperparameter tuning;
   f. final model fitting and held-out-subject evaluation.

4. Reproducibility outputs
   The pipeline records per-fold and per-subject performance, aggregate
   predictions, selected-feature identities, feature-selection
   frequencies, within-window Jaccard stability, ANOVA scores, and the
   number of features remaining after variance and correlation filters.

Expected input data
-------------------
Each window CSV (for example, ``common567_1min.csv``) must contain:

- ``Subject``: participant identifier used as the LOSO grouping variable;
- ``Stress Stage``: class label;
- 567 feature columns named ``<feature_name>_<channel>``.

The supported channel suffixes are:
``Acc-1``, ``Acc-2``, ``Acc-3``, ``EDA``, ``HR``, ``SpO2``, and ``Temp``.

The six window files should contain the same 567 candidate-feature names.
Features that are constant within a particular LOSO training fold are
removed only within that fold.

Correlation pruning
-------------------
Within each outer training fold, features with absolute Pearson
correlation greater than ``corr_threshold`` are pruned deterministically.
For each correlated pair, the later feature in the current column order
is removed. The resulting training-derived mask is applied unchanged to
the held-out subject. Setting ``corr_threshold=None`` disables this step.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


# ============================================================
# 1. MODEL REGISTRY
# ============================================================

# The Dummy classifier provides a majority-class baseline. It is not
# hyperparameter tuned and does not expose feature importances.
BASE_MODELS: Dict[str, object] = {
    "logreg": LogisticRegression(max_iter=1000),
    "rf": RandomForestClassifier(random_state=42),
    "svm": SVC(kernel="rbf", probability=True),
    "xgb": XGBClassifier(
        n_estimators=200,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=42,
    ),
    "dummy": DummyClassifier(strategy="most_frequent"),
}

# Hyperparameter grids for models tuned inside the outer LOSO training
# fold. The inner cross-validation is group-aware, so participants do
# not overlap between inner-training and inner-validation splits.
PARAM_GRIDS: Dict[str, dict] = {
    "logreg": {"C": [0.01, 0.1, 1.0]},
    "rf": {"n_estimators": [100, 200], "max_depth": [None, 5]},
    "svm": {"C": [0.1, 1.0, 10.0], "gamma": ["scale", "auto"]},
    "xgb": {"learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
}

MODEL_DISPLAY: Dict[str, str] = {
    "logreg": "LR",
    "rf": "RF",
    "svm": "SVM",
    "xgb": "XGB",
    "dummy": "Dummy",
}

PRIMARY_MODELS: List[str] = ["logreg", "rf", "svm", "xgb"]
ALL_MODELS: List[str] = PRIMARY_MODELS + ["dummy"]


# ============================================================
# 2. MODALITY / CHANNEL DEFINITIONS
# ============================================================

# Feature names end with a channel suffix. ``rsplit('_', 1)`` is used
# because the feature base name itself can contain underscores.
MODALITY_CHANNELS: Dict[str, List[str]] = {
    "ACC": ["Acc-1", "Acc-2", "Acc-3"],
    "HR": ["HR"],
    "SpO2": ["SpO2"],
    "EDA": ["EDA"],
    "ST": ["Temp"],
}

CHANNEL_TO_MODALITY: Dict[str, str] = {
    "Acc-1": "Accelerometer",
    "Acc-2": "Accelerometer",
    "Acc-3": "Accelerometer",
    "HR": "Heart rate",
    "SpO2": "Oxygen saturation",
    "EDA": "Electrodermal activity",
    "Temp": "Skin temperature",
}

ID_COLS = ["Subject", "Stress Stage"]


def get_channel(column_name: str) -> str:
    """Return the final underscore-delimited channel suffix."""
    return column_name.rsplit("_", 1)[-1]


def get_feature_base_name(column_name: str) -> str:
    """Return a feature name without its final channel suffix."""
    return column_name.rsplit("_", 1)[0]


def filter_modality(df: pd.DataFrame, exclude: str) -> pd.DataFrame:
    """
    Remove all feature columns belonging to one modality.

    Parameters
    ----------
    df : pandas.DataFrame
        Data containing ``Subject``, ``Stress Stage``, and feature
        columns named ``<feature>_<channel>``.
    exclude : str
        A key from ``MODALITY_CHANNELS``. For example, ``"ACC"`` removes
        all features from Acc-1, Acc-2, and Acc-3.

    Returns
    -------
    pandas.DataFrame
        A new frame containing the identifier columns and all features
        not belonging to the excluded modality.
    """
    if exclude not in MODALITY_CHANNELS:
        raise ValueError(
            f"Unknown modality '{exclude}'. Valid options: "
            f"{list(MODALITY_CHANNELS)}"
        )

    drop_channels = set(MODALITY_CHANNELS[exclude])
    keep_cols = [
        col
        for col in df.columns
        if col in ID_COLS or get_channel(col) not in drop_channels
    ]
    return df.loc[:, keep_cols].copy()


def keep_only_modality(df: pd.DataFrame, modality: str) -> pd.DataFrame:
    """
    Retain only feature columns belonging to one modality.

    This function is used for the ACC-only condition. Identifier columns
    are always retained.

    Parameters
    ----------
    df : pandas.DataFrame
        Data containing ``Subject``, ``Stress Stage``, and feature
        columns named ``<feature>_<channel>``.
    modality : str
        A key from ``MODALITY_CHANNELS``. For example, ``"ACC"`` retains
        features from Acc-1, Acc-2, and Acc-3 only.

    Returns
    -------
    pandas.DataFrame
        A new frame containing the identifier columns and only the
        requested modality's features.
    """
    if modality not in MODALITY_CHANNELS:
        raise ValueError(
            f"Unknown modality '{modality}'. Valid options: "
            f"{list(MODALITY_CHANNELS)}"
        )

    keep_channels = set(MODALITY_CHANNELS[modality])
    keep_cols = [
        col
        for col in df.columns
        if col in ID_COLS or get_channel(col) in keep_channels
    ]
    return df.loc[:, keep_cols].copy()


def infer_channel_and_modality(feature_name: str) -> Tuple[str, str]:
    """Return ``(channel, human-readable modality)`` for a feature."""
    channel = get_channel(feature_name)
    modality = CHANNEL_TO_MODALITY.get(channel, "Unknown")
    return channel, modality


def infer_feature_family(feature_name: str) -> str:
    """
    Assign a broad feature family for reporting tables.

    The categories are frequency-domain, entropy/nonlinear,
    fractal/nonlinear, complexity/nonlinear, and time-domain/statistical.
    """
    base = get_feature_base_name(feature_name).lower()

    if base.startswith("fd_") or base == "spectralentropy":
        return "Frequency-domain"
    if "entropy" in base:
        return "Entropy/nonlinear"
    if any(
        token in base
        for token in ("higuchi", "katz", "petrosian", "detrendedfluctuation")
    ):
        return "Fractal/nonlinear"
    if any(token in base for token in ("hjorth", "lempelziv", "fisherinfo")):
        return "Complexity/nonlinear"
    return "Time-domain/statistical"


# ============================================================
# 3. LABEL ENCODING
# ============================================================


def encode_labels(
    df: pd.DataFrame,
    label_col: str = "Stress Stage",
) -> Tuple[np.ndarray, LabelEncoder]:
    """Label-encode the target column and return ``(y, encoder)``."""
    encoder = LabelEncoder()
    y = encoder.fit_transform(df[label_col])
    return y, encoder


# ============================================================
# 4. RESULT CONTAINER
# ============================================================


@dataclass
class LOSOResult:
    """Container for all outputs from one ``run_loso_experiment`` call.

    Attributes
    ----------
    label : str
        Human-readable run identifier, such as
        ``"E1_four_class / 1min / Full"``.
    summary_df : pandas.DataFrame
        One row per model with mean accuracy, mean macro-F1, and
        percentile bootstrap confidence intervals.
    feature_df : pandas.DataFrame
        Aggregate selected-feature frequencies across outer LOSO folds.
    importance_df : pandas.DataFrame
        Aggregated model-derived feature importances. RBF-SVM and Dummy
        contribute zeros because they do not expose direct importances.
    fold_scores : dict
        Per-fold accuracy and macro-F1 in outer-LOSO iteration order.
    subject_scores : dict
        Per-subject accuracy and macro-F1 keyed by participant ID.
    stability : float
        Mean pairwise Jaccard similarity among the fold-specific selected
        feature sets.
    all_preds : dict
        Aggregated true and predicted labels for confusion matrices.
    fold_feature_df : pandas.DataFrame
        One row per selected feature per fold, including ANOVA rank,
        ANOVA score, p-value, post-variance feature count, post-correlation
        feature count, and the applied correlation threshold.
    class_labels : list of str
        Human-readable class labels aligned with encoded class order.
    n_folds : int
        Number of outer LOSO folds.
    k_selected : int or float
        User-supplied ``k`` for SelectKBest.
    """

    label: str
    summary_df: pd.DataFrame
    feature_df: pd.DataFrame
    importance_df: pd.DataFrame
    fold_scores: dict
    subject_scores: dict
    stability: float
    all_preds: dict
    fold_feature_df: pd.DataFrame
    class_labels: List[str]
    n_folds: int
    k_selected: object


# ============================================================
# 5. STATISTICAL HELPERS
# ============================================================


def bootstrap_ci(
    scores,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
):
    """Return the mean and percentile bootstrap CI for a score vector."""
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        raise ValueError("bootstrap_ci requires at least one score.")

    boot_means = rng.choice(
        scores,
        size=(n_boot, len(scores)),
        replace=True,
    ).mean(axis=1)
    lower_pct = (alpha / 2) * 100
    upper_pct = (1 - alpha / 2) * 100
    return (
        scores.mean(),
        np.percentile(boot_means, lower_pct),
        np.percentile(boot_means, upper_pct),
    )


def bootstrap_diff_ci(
    a,
    b,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
):
    """Return a percentile bootstrap CI for the paired mean difference ``a-b``."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Paired arrays must have identical shapes.")
    if a.size == 0:
        raise ValueError("bootstrap_diff_ci requires at least one pair.")

    rng = np.random.default_rng(seed)
    diff = a - b
    boot_means = rng.choice(
        diff,
        size=(n_boot, len(diff)),
        replace=True,
    ).mean(axis=1)
    lower_pct = (alpha / 2) * 100
    upper_pct = (1 - alpha / 2) * 100
    return (
        np.percentile(boot_means, lower_pct),
        np.percentile(boot_means, upper_pct),
    )


def cohens_d_paired(a, b) -> float:
    """Return Cohen's dz for paired scores ``a`` and ``b``."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Paired arrays must have identical shapes.")

    diff = a - b
    sd = diff.std(ddof=1)
    if np.isclose(sd, 0.0):
        return 0.0 if np.isclose(diff.mean(), 0.0) else np.inf * np.sign(diff.mean())
    return float(diff.mean() / sd)


def compute_feature_stability(feature_sets: List[set]) -> float:
    """Return mean pairwise Jaccard similarity across fold-specific sets."""
    if len(feature_sets) < 2:
        return np.nan

    similarities = []
    for set_a, set_b in combinations(feature_sets, 2):
        union = set_a | set_b
        similarities.append(len(set_a & set_b) / len(union) if union else 1.0)
    return float(np.mean(similarities))


def format_ci(mean: float, ci_tuple) -> str:
    """Format a mean and confidence interval as ``mean (lower-upper)``."""
    return f"{mean:.3f} ({ci_tuple[0]:.3f}-{ci_tuple[1]:.3f})"


def sorted_subjects(subject_ids) -> List:
    """
    Sort participant identifiers in numeric-aware canonical order.

    This prevents lexicographic ordering such as S1, S10, S11, ..., S2
    when constructing paired subject-level comparisons across windows or
    experimental conditions.
    """

    def sort_key(subject):
        digits = "".join(char for char in str(subject) if char.isdigit())
        return int(digits) if digits else str(subject)

    return sorted(subject_ids, key=sort_key)


def paired_f1(result: LOSOResult, model: str) -> np.ndarray:
    """Return subject-aligned macro-F1 scores for paired comparisons."""
    if model not in result.subject_scores:
        raise KeyError(f"Model '{model}' is not present in result '{result.label}'.")

    scores = result.subject_scores[model]
    subjects = sorted_subjects(scores.keys())
    return np.asarray([scores[subject]["f1"] for subject in subjects], dtype=float)


# ============================================================
# 6. FOLD-WISE CORRELATION PRUNING
# ============================================================


def fit_correlation_filter(
    X_train: np.ndarray,
    feature_names: Sequence[str],
    threshold: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit deterministic Pearson-correlation pruning on training data only.

    The procedure mirrors the earlier upper-triangle rule while placing
    it correctly inside each outer LOSO fold. For every pair whose
    absolute Pearson correlation is greater than ``threshold``, the
    later feature in the current column order is removed.

    Parameters
    ----------
    X_train : numpy.ndarray
        Training-fold matrix after exact zero-variance removal.
    feature_names : sequence of str
        Names aligned with the columns of ``X_train``.
    threshold : float, default=0.95
        Absolute Pearson-correlation threshold. Must lie in ``[0, 1]``.

    Returns
    -------
    keep_mask : numpy.ndarray of bool
        Mask indicating which columns are retained.
    retained_feature_names : numpy.ndarray
        Feature names retained by ``keep_mask``.

    Notes
    -----
    The returned mask must be applied unchanged to the held-out subject.
    Correlations are never recomputed using test data.
    """
    X_train = np.asarray(X_train, dtype=float)
    feature_names = np.asarray(feature_names, dtype=object)

    if X_train.ndim != 2:
        raise ValueError("X_train must be a two-dimensional matrix.")
    if X_train.shape[1] != len(feature_names):
        raise ValueError(
            "The number of feature names must match the number of X_train columns."
        )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Correlation threshold must lie between 0 and 1.")

    n_features = X_train.shape[1]
    if n_features <= 1:
        keep_mask = np.ones(n_features, dtype=bool)
        return keep_mask, feature_names.copy()

    corr_matrix = np.abs(np.corrcoef(X_train, rowvar=False))

    # VarianceThreshold should already have removed constant columns.
    # Numerical edge cases are handled conservatively so that NaN does
    # not trigger an arbitrary feature removal.
    corr_matrix = np.nan_to_num(
        corr_matrix,
        nan=0.0,
        posinf=1.0,
        neginf=1.0,
    )

    upper_triangle = np.triu(
        np.ones(corr_matrix.shape, dtype=bool),
        k=1,
    )
    columns_to_drop = np.any(
        (corr_matrix > threshold) & upper_triangle,
        axis=0,
    )
    keep_mask = ~columns_to_drop

    return keep_mask, feature_names[keep_mask]


# ============================================================
# 7. FEATURE-IMPORTANCE EXTRACTION
# ============================================================


def extract_importances(model_name: str, model, n_features: int) -> np.ndarray:
    """Return a per-feature importance vector where the model supports it."""
    if model_name in ("rf", "xgb"):
        return np.asarray(model.feature_importances_, dtype=float)
    if model_name == "logreg":
        return np.abs(model.coef_).mean(axis=0)

    # RBF-SVM and Dummy do not expose direct feature importances.
    return np.zeros(n_features, dtype=float)


# ============================================================
# 8. GROUP-AWARE INNER HYPERPARAMETER TUNING
# ============================================================


def tune_model(
    name: str,
    X_train,
    y_train,
    groups_train,
    n_inner_splits: int = 5,
):
    """
    Tune and fit one model using group-aware inner cross-validation.

    Participants do not overlap between inner-training and
    inner-validation folds. Models without a parameter grid, including
    the Dummy baseline, are fitted directly.
    """
    if name not in BASE_MODELS:
        raise KeyError(f"Unknown model '{name}'. Available models: {list(BASE_MODELS)}")

    base_model = clone(BASE_MODELS[name])

    if name not in PARAM_GRIDS:
        base_model.fit(X_train, y_train)
        return base_model

    n_groups = len(np.unique(groups_train))
    n_splits = min(n_inner_splits, n_groups)

    if n_splits < 2 or len(X_train) < n_splits * 2:
        base_model.fit(X_train, y_train)
        return base_model

    inner_cv = GroupKFold(n_splits=n_splits)
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=PARAM_GRIDS[name],
        cv=inner_cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    grid_search.fit(X_train, y_train, groups=groups_train)
    return grid_search.best_estimator_


# ============================================================
# 9. OUTER LOSO ENGINE
# ============================================================


def run_loso_experiment(
    df: pd.DataFrame,
    k=10,
    feature_filter: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
    tune: bool = True,
    models: Optional[List[str]] = None,
    class_labels: Optional[List[str]] = None,
    label: str = "",
    corr_threshold: Optional[float] = 0.95,
) -> LOSOResult:
    """
    Run nested leave-one-subject-out classification.

    All data-dependent transformations are fitted only on the outer
    training subjects and then applied unchanged to the held-out subject.

    Fold-wise sequence
    ------------------
    1. Standardise using training-fold means and standard deviations.
    2. Remove exact zero-variance features using training data only.
    3. Remove redundant features using training-fold absolute Pearson
       correlations greater than ``corr_threshold``.
    4. Select the top ``k`` features by ANOVA F-score using training data.
    5. Optionally tune model hyperparameters with GroupKFold using only
       the outer training subjects.
    6. Fit each requested model and evaluate the held-out subject.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain ``Subject``, ``Stress Stage``, and feature columns.
    k : int or float, default=10
        Number of features retained by SelectKBest. A float strictly
        between 0 and 1 is interpreted as a proportion of the
        post-correlation feature pool. The current manuscript design uses
        a fixed ``k=10`` across Full, No-ACC, and ACC-only conditions.
    feature_filter : callable or None
        Optional pre-split column filter used to define an analysis
        condition. Examples include removing ACC or retaining ACC only.
        The filter must not inspect labels or calculate data-dependent
        statistics.
    tune : bool, default=True
        Whether to perform group-aware inner GridSearchCV for LR, RF,
        SVM, and XGB. The Dummy model is never tuned.
    models : list of str or None
        Model keys to run. Defaults to ``ALL_MODELS``.
    class_labels : list of str or None
        Human-readable class labels aligned with the sorted encoded
        target values. If omitted, the original encoded values are used
        as strings.
    label : str
        Human-readable identifier attached to the returned result.
    corr_threshold : float or None, default=0.95
        Absolute Pearson-correlation threshold used for fold-wise
        redundancy pruning. Correlations are calculated from outer
        training data only. Pass ``None`` to disable correlation pruning.

    Returns
    -------
    LOSOResult
        Structured performance, prediction, feature-selection, and
        stability outputs.
    """
    required_columns = set(ID_COLS)
    missing_id_columns = required_columns.difference(df.columns)
    if missing_id_columns:
        raise ValueError(
            f"Input data are missing required columns: {sorted(missing_id_columns)}"
        )

    if models is None:
        models = ALL_MODELS
    unknown_models = [model for model in models if model not in BASE_MODELS]
    if unknown_models:
        raise ValueError(f"Unknown model keys: {unknown_models}")

    if corr_threshold is not None and not 0.0 <= corr_threshold <= 1.0:
        raise ValueError("corr_threshold must be None or a value between 0 and 1.")

    working_df = df.copy()
    if feature_filter is not None:
        working_df = feature_filter(working_df)

    feature_cols = [col for col in working_df.columns if col not in ID_COLS]
    if not feature_cols:
        raise ValueError("No feature columns remain after applying feature_filter.")

    # The uploaded common567 data contain no missing values. Explicitly
    # fail here rather than allowing silent downstream behaviour if a
    # future dataset introduces NaN or infinite values.
    X_frame = working_df.loc[:, feature_cols]
    if X_frame.isna().any().any():
        n_missing = int(X_frame.isna().sum().sum())
        raise ValueError(
            f"Feature matrix contains {n_missing} missing values. "
            "Add fold-wise imputation before running this pipeline."
        )

    X_raw = X_frame.to_numpy(dtype=float)
    if not np.isfinite(X_raw).all():
        raise ValueError(
            "Feature matrix contains non-finite values. Clean or impute them "
            "inside the training folds before classification."
        )

    groups = working_df["Subject"].to_numpy()
    y, label_encoder = encode_labels(working_df)

    if class_labels is None:
        class_labels = [str(value) for value in label_encoder.classes_]
    elif len(class_labels) != len(label_encoder.classes_):
        raise ValueError(
            "class_labels length does not match the number of encoded classes: "
            f"{len(class_labels)} supplied versus {len(label_encoder.classes_)} present."
        )

    logo = LeaveOneGroupOut()

    fold_scores = defaultdict(lambda: {"acc": [], "f1": []})
    subject_scores = defaultdict(dict)
    feature_counts = defaultdict(int)
    feature_sets: List[set] = []
    importance_store = defaultdict(list)
    all_preds = defaultdict(lambda: {"y_true": [], "y_pred": []})
    fold_feature_rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(
        logo.split(X_raw, y, groups),
        start=1,
    ):
        subject_id = groups[test_idx][0]
        X_train_raw = X_raw[train_idx]
        X_test_raw = X_raw[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]
        groups_train = groups[train_idx]

        # 1. Standardisation fitted only on the outer training subjects.
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_raw)
        X_test_scaled = scaler.transform(X_test_raw)

        # 2. Exact zero-variance removal fitted only on training data.
        variance_filter = VarianceThreshold(threshold=0.0)
        X_train_variance = variance_filter.fit_transform(X_train_scaled)
        X_test_variance = variance_filter.transform(X_test_scaled)
        variance_feature_names = np.asarray(feature_cols, dtype=object)[
            variance_filter.get_support()
        ]
        n_after_variance = X_train_variance.shape[1]

        if n_after_variance == 0:
            raise ValueError(
                f"Fold {fold_idx} (held-out subject {subject_id}) has no features "
                "after zero-variance filtering."
            )

        # 3. Pearson-correlation pruning fitted only on training data.
        if corr_threshold is not None:
            correlation_keep_mask, correlation_feature_names = fit_correlation_filter(
                X_train_variance,
                variance_feature_names,
                threshold=corr_threshold,
            )
            X_train_correlation = X_train_variance[:, correlation_keep_mask]
            X_test_correlation = X_test_variance[:, correlation_keep_mask]
        else:
            correlation_feature_names = variance_feature_names
            X_train_correlation = X_train_variance
            X_test_correlation = X_test_variance

        n_after_correlation = X_train_correlation.shape[1]
        if n_after_correlation == 0:
            raise ValueError(
                f"Fold {fold_idx} (held-out subject {subject_id}) has no features "
                "after correlation pruning."
            )

        # 4. ANOVA F-score selection fitted only on training data.
        if isinstance(k, float) and 0.0 < k < 1.0:
            k_actual = max(1, int(round(k * n_after_correlation)))
        else:
            k_actual = min(int(k), n_after_correlation)

        if k_actual < 1:
            raise ValueError("SelectKBest must retain at least one feature.")

        selector = SelectKBest(score_func=f_classif, k=k_actual)
        X_train_selected = selector.fit_transform(X_train_correlation, y_train)
        X_test_selected = selector.transform(X_test_correlation)

        selected_indices = selector.get_support(indices=True)
        selected_features = correlation_feature_names[selected_indices]
        selected_scores = selector.scores_[selected_indices]
        selected_p_values = selector.pvalues_[selected_indices]

        # Rank the selected features within this fold by descending F-score.
        rank_order = np.argsort(selected_scores)[::-1]
        feature_to_rank = {
            selected_features[index]: rank + 1
            for rank, index in enumerate(rank_order)
        }

        feature_sets.append(set(selected_features))
        for feature in selected_features:
            feature_counts[feature] += 1

        for feature, score, p_value in zip(
            selected_features,
            selected_scores,
            selected_p_values,
        ):
            fold_feature_rows.append(
                {
                    "fold": fold_idx,
                    "heldout_subject": subject_id,
                    "feature": feature,
                    "feature_rank_within_fold": feature_to_rank[feature],
                    "anova_f_score": float(score),
                    "anova_p_value": float(p_value),
                    "k_selected": k_actual,
                    "n_features_after_variance_filter": n_after_variance,
                    "n_features_after_correlation_filter": n_after_correlation,
                    "correlation_threshold": corr_threshold,
                }
            )

        # 5/6. Group-aware tuning, fitting, and held-out evaluation.
        for model_name in models:
            if tune:
                fitted_model = tune_model(
                    model_name,
                    X_train_selected,
                    y_train,
                    groups_train,
                )
            else:
                fitted_model = clone(BASE_MODELS[model_name])
                fitted_model.fit(X_train_selected, y_train)

            y_pred = fitted_model.predict(X_test_selected)

            accuracy = accuracy_score(y_test, y_pred)
            macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

            fold_scores[model_name]["acc"].append(float(accuracy))
            fold_scores[model_name]["f1"].append(float(macro_f1))
            subject_scores[model_name][subject_id] = {
                "acc": float(accuracy),
                "f1": float(macro_f1),
            }

            all_preds[model_name]["y_true"].extend(y_test.tolist())
            all_preds[model_name]["y_pred"].extend(y_pred.tolist())

            importances = extract_importances(
                model_name,
                fitted_model,
                X_train_selected.shape[1],
            )
            for feature, importance in zip(selected_features, importances):
                importance_store[feature].append(float(importance))

    # Aggregate model performance with subject-level bootstrap CIs.
    summary_rows = []
    for model_name in models:
        accuracy_mean, accuracy_low, accuracy_high = bootstrap_ci(
            fold_scores[model_name]["acc"]
        )
        f1_mean, f1_low, f1_high = bootstrap_ci(
            fold_scores[model_name]["f1"]
        )
        summary_rows.append(
            {
                "model": model_name,
                "accuracy_mean": accuracy_mean,
                "accuracy_ci": (accuracy_low, accuracy_high),
                "f1_mean": f1_mean,
                "f1_ci": (f1_low, f1_high),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    # Aggregate selected-feature frequency across outer LOSO folds.
    n_folds = len(np.unique(groups))
    feature_df = pd.DataFrame(
        {
            "feature": list(feature_counts.keys()),
            "selected_in_n_folds": list(feature_counts.values()),
            "n_folds": n_folds,
        }
    )
    feature_df["frequency"] = feature_df["selected_in_n_folds"] / n_folds
    feature_df = feature_df.sort_values(
        ["frequency", "feature"],
        ascending=[False, True],
    ).reset_index(drop=True)

    # Aggregate available model-derived importances. The values combine
    # model families and are therefore intended for exploratory summaries,
    # not as a model-agnostic causal importance measure.
    importance_df = pd.DataFrame(
        {
            "feature": list(importance_store.keys()),
            "importance_mean": [
                np.mean(values) for values in importance_store.values()
            ],
            "importance_std": [
                np.std(values) for values in importance_store.values()
            ],
        }
    )
    if not importance_df.empty:
        importance_df = importance_df.sort_values(
            "importance_mean",
            ascending=False,
        ).reset_index(drop=True)

    stability = compute_feature_stability(feature_sets)
    fold_feature_df = pd.DataFrame(fold_feature_rows)

    return LOSOResult(
        label=label,
        summary_df=summary_df,
        feature_df=feature_df,
        importance_df=importance_df,
        fold_scores=dict(fold_scores),
        subject_scores=dict(subject_scores),
        stability=stability,
        all_preds=dict(all_preds),
        fold_feature_df=fold_feature_df,
        class_labels=list(class_labels),
        n_folds=n_folds,
        k_selected=k,
    )
