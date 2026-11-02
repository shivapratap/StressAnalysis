#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fully nested subject-independent classification of labelled protocol conditions.

The primary analysis uses 245 precomputed features across seven channels.
Each outer LOSO fold tunes a complete preprocessing-and-classifier Pipeline
with grouped inner CV. Scaling, variance filtering, deterministic Pearson
correlation pruning and supervised ANOVA selection are independently fitted
inside every inner-training split. GridSearchCV refits the chosen full
pipeline on all outer-training participants before held-out prediction.

Legacy aggregate fields are retained for table/figure compatibility. New
outputs retain participant-linked predictions, inner split membership,
search results and model-specific feature importances. The legacy reference
module preserves the submitted implementation unchanged.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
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
    "svm": SVC(kernel="rbf", probability=True, random_state=42),
    "xgb": XGBClassifier(
        n_estimators=200,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=1,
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
    predictions_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    tuning_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    inner_cv_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    importance_by_model_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    inner_feature_df: pd.DataFrame = field(default_factory=pd.DataFrame)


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


class FoldPreprocessor(TransformerMixin, BaseEstimator):
    """Cloneable training-only scaling, variance/correlation pruning and ANOVA.

    GridSearchCV clones and fits this complete transformer independently for
    each inner-training split. Feature names and original row IDs are retained
    for auditing; neither is used as a predictor.
    """

    def __init__(self, k=10, corr_threshold=0.95):
        self.k = k
        self.corr_threshold = corr_threshold

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.fit_row_ids_ = X.index.to_numpy(copy=True)
        else:
            self.feature_names_in_ = np.asarray(
                [f"x{i}" for i in range(np.asarray(X).shape[1])], dtype=object
            )
            self.fit_row_ids_ = None
        values = np.asarray(X, dtype=float)
        self.n_features_in_ = values.shape[1]
        self.scaler_ = StandardScaler().fit(values)
        scaled = self.scaler_.transform(values)
        self.variance_filter_ = VarianceThreshold(threshold=0.0).fit(scaled)
        varying = self.variance_filter_.transform(scaled)
        names = self.feature_names_in_[self.variance_filter_.get_support()]
        self.n_after_variance_ = varying.shape[1]
        if self.corr_threshold is None:
            self.correlation_keep_mask_ = np.ones(len(names), dtype=bool)
            self.correlation_feature_names_ = names
        else:
            self.correlation_keep_mask_, self.correlation_feature_names_ = (
                fit_correlation_filter(varying, names, self.corr_threshold)
            )
        reduced = varying[:, self.correlation_keep_mask_]
        self.n_after_correlation_ = reduced.shape[1]
        if self.n_after_correlation_ == 0:
            raise ValueError("No features remain after correlation pruning.")
        if isinstance(self.k, float) and 0.0 < self.k < 1.0:
            k_actual = max(1, int(round(self.k * reduced.shape[1])))
        else:
            k_actual = min(int(self.k), reduced.shape[1])
        if k_actual < 1:
            raise ValueError("SelectKBest must retain at least one feature.")
        self.selector_ = SelectKBest(f_classif, k=k_actual).fit(reduced, y)
        self.selected_features_ = self.correlation_feature_names_[
            self.selector_.get_support()
        ]
        return self

    def transform(self, X):
        check_is_fitted(self, "selector_")
        if isinstance(X, pd.DataFrame) and not np.array_equal(
            X.columns.to_numpy(), self.feature_names_in_
        ):
            raise ValueError("Feature names and order differ from training data.")
        scaled = self.scaler_.transform(np.asarray(X, dtype=float))
        varying = self.variance_filter_.transform(scaled)
        return self.selector_.transform(varying[:, self.correlation_keep_mask_])

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selector_")
        return self.selected_features_.copy()


def tune_model(
    name: str, X_train, y_train, groups_train, n_inner_splits: int = 5,
    k=10, corr_threshold=0.95, tune: bool = True, n_jobs: int = 1,
):
    """Fit a complete pipeline, nesting every learned transform inside CV.

    The inner objective retains the submitted pooled-validation macro-F1
    definition, with a fixed class set. Outer summaries average participant
    macro-F1. These estimands are recorded explicitly in the pilot manifest.
    """
    if name not in BASE_MODELS:
        raise KeyError(f"Unknown model {name!r}")
    pipeline = Pipeline([
        ("preprocess", FoldPreprocessor(k=k, corr_threshold=corr_threshold)),
        ("model", clone(BASE_MODELS[name])),
    ])
    pipeline.best_params_ = {}
    pipeline.best_inner_score_ = np.nan
    pipeline.search_results_ = pd.DataFrame()
    if not tune or name not in PARAM_GRIDS:
        return pipeline.fit(X_train, y_train)
    n_groups = len(np.unique(groups_train))
    n_splits = min(n_inner_splits, n_groups)
    if n_splits < 2:
        raise ValueError("Nested tuning requires at least two training subjects.")
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={f"model__{key}": value for key, value in PARAM_GRIDS[name].items()},
        cv=GroupKFold(n_splits=n_splits),
        scoring=make_scorer(f1_score, average="macro",
                            labels=np.unique(y_train), zero_division=0),
        n_jobs=n_jobs, pre_dispatch=n_jobs if n_jobs > 0 else "2*n_jobs",
        refit=True, error_score="raise", return_train_score=False,
    )
    search.fit(X_train, y_train, groups=groups_train)
    fitted = search.best_estimator_
    fitted.best_params_ = search.best_params_
    fitted.best_inner_score_ = float(search.best_score_)
    fitted.search_results_ = pd.DataFrame(search.cv_results_)
    return fitted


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
    n_inner_splits: int = 5,
    n_jobs: int = 1,
    capture_inner_features: bool = False,
) -> LOSOResult:
    """
    Run nested leave-one-subject-out classification.

    All data-dependent transformations are fitted only on the outer
    training subjects and then applied unchanged to the held-out subject.

    Fold-wise sequence
    ------------------
    Grouped inner CV fits and scores complete preprocessing/model pipelines.
    The winning full pipeline is refitted on outer training participants and
    applied unchanged to the held-out participant. With tune=False, the full
    pipeline is fitted once per outer fold with fixed classifier settings.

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
        redundancy pruning, refitted within each inner training split.
        Pass ``None`` to disable correlation pruning.
    n_inner_splits : int, default=5
        Number of participant-grouped inner validation folds.
    n_jobs : int, default=1
        Parallel candidate/split evaluations within GridSearchCV.
    capture_inner_features : bool, default=False
        Save labelled training-only preprocessing reconstructions for each
        inner split, including untuned reference models. This audit does not
        fit classifiers or alter the searched pipelines or their settings.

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

    # The supplied feature tables contain no missing values. Explicitly
    # fail here rather than allowing silent downstream behaviour if a
    # future dataset introduces NaN or infinite values.
    X_frame = working_df.loc[:, feature_cols]
    if X_frame.isna().any().any():
        n_missing = int(X_frame.isna().sum().sum())
        raise ValueError(
            f"Feature matrix contains {n_missing} missing values. "
            "Add fold-wise imputation before running this pipeline."
        )

    X_frame = X_frame.reset_index(drop=True)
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
    prediction_rows, tuning_frames, inner_rows, importance_rows = [], [], [], []
    inner_feature_rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(
        logo.split(X_raw, y, groups),
        start=1,
    ):
        subject_id = groups[test_idx][0]
        X_train_raw = X_frame.iloc[train_idx]
        X_test_raw = X_frame.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train = groups[train_idx]
        if capture_inner_features or (tune and any(m in PARAM_GRIDS for m in models)):
            inner_cv = GroupKFold(n_splits=min(n_inner_splits, len(np.unique(groups_train))))
            for split, (inner_train, inner_valid) in enumerate(
                inner_cv.split(X_train_raw, y_train, groups_train), start=1
            ):
                if capture_inner_features:
                    # Labelled reconstruction: preprocessing has no model-grid
                    # parameters, so every candidate uses this same selection.
                    # Fit exclusively on inner-training rows; never classifiers.
                    audit_prep = FoldPreprocessor(k=k, corr_threshold=corr_threshold)
                    audit_prep.fit(X_train_raw.iloc[inner_train], y_train[inner_train])
                    for feature in audit_prep.selected_features_:
                        inner_feature_rows.append({
                            "fold": fold_idx, "heldout_subject": subject_id,
                            "inner_split": split, "feature": feature,
                            "k_selected": len(audit_prep.selected_features_),
                            "n_features_after_variance_filter": audit_prep.n_after_variance_,
                            "n_features_after_correlation_filter": audit_prep.n_after_correlation_,
                            "record_method": "inner_training_preprocessing_reconstruction",
                            "shared_across_candidates": True,
                        })
                for role, positions in (("train", inner_train), ("validation", inner_valid)):
                    for position in positions:
                        inner_rows.append({
                            "fold": fold_idx, "heldout_subject": subject_id,
                            "inner_split": split, "role": role,
                            "row_id": int(train_idx[position]),
                            "subject": groups_train[position],
                        })

        reference_features = None
        for model_name in models:
            fitted_pipeline = tune_model(
                model_name, X_train_raw, y_train, groups_train,
                n_inner_splits=n_inner_splits, k=k,
                corr_threshold=corr_threshold, tune=tune, n_jobs=n_jobs,
            )
            prep = fitted_pipeline.named_steps["preprocess"]
            selected_features = prep.selected_features_
            if reference_features is None:
                reference_features = selected_features.copy()
                selected_indices = prep.selector_.get_support(indices=True)
                selected_scores = prep.selector_.scores_[selected_indices]
                selected_p_values = prep.selector_.pvalues_[selected_indices]
                ranks = np.argsort(selected_scores)[::-1]
                feature_to_rank = {selected_features[index]: rank + 1
                                   for rank, index in enumerate(ranks)}
                feature_sets.append(set(selected_features))
                for feature, score, p_value in zip(
                    selected_features, selected_scores, selected_p_values
                ):
                    feature_counts[feature] += 1
                    fold_feature_rows.append({
                        "fold": fold_idx, "heldout_subject": subject_id,
                        "feature": feature,
                        "feature_rank_within_fold": feature_to_rank[feature],
                        "anova_f_score": float(score), "anova_p_value": float(p_value),
                        "k_selected": len(selected_features),
                        "n_features_after_variance_filter": prep.n_after_variance_,
                        "n_features_after_correlation_filter": prep.n_after_correlation_,
                        "correlation_threshold": corr_threshold,
                    })
            elif not np.array_equal(reference_features, selected_features):
                raise AssertionError("Outer refit preprocessing differs across classifiers.")

            y_pred = fitted_pipeline.predict(X_test_raw)
            accuracy = accuracy_score(y_test, y_pred)
            macro_f1 = f1_score(y_test, y_pred, labels=np.arange(len(class_labels)),
                                average="macro", zero_division=0)
            fold_scores[model_name]["acc"].append(float(accuracy))
            fold_scores[model_name]["f1"].append(float(macro_f1))
            subject_scores[model_name][subject_id] = {
                "acc": float(accuracy), "f1": float(macro_f1),
            }
            all_preds[model_name]["y_true"].extend(y_test.tolist())
            all_preds[model_name]["y_pred"].extend(y_pred.tolist())
            for row_id, true, pred in zip(test_idx, y_test, y_pred):
                prediction_rows.append({
                    "label": label, "fold": fold_idx, "subject": subject_id,
                    "row_id": int(row_id), "model": model_name,
                    "true_code": label_encoder.classes_[true],
                    "predicted_code": label_encoder.classes_[pred],
                    "true_label": class_labels[true], "predicted_label": class_labels[pred],
                    "correct": bool(true == pred),
                })
            search_rows = fitted_pipeline.search_results_.copy()
            if search_rows.empty:
                search_rows = pd.DataFrame([{"params": {}, "mean_test_score": np.nan}])
            search_rows["fold"] = fold_idx
            search_rows["heldout_subject"] = subject_id
            search_rows["model"] = model_name
            search_rows["best_params"] = [fitted_pipeline.best_params_] * len(search_rows)
            search_rows["best_inner_score"] = fitted_pipeline.best_inner_score_
            search_rows["tuned"] = bool(tune and model_name in PARAM_GRIDS)
            tuning_frames.append(search_rows)
            importances = extract_importances(
                model_name, fitted_pipeline.named_steps["model"], len(selected_features)
            )
            for feature, importance in zip(selected_features, importances):
                importance_store[feature].append(float(importance))
                importance_rows.append({"fold": fold_idx, "heldout_subject": subject_id,
                                        "model": model_name, "feature": feature,
                                        "importance": float(importance)})
        print(f"[{label}] outer fold {fold_idx}/{len(np.unique(groups))} "
              f"subject={subject_id} complete", flush=True)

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
        predictions_df=pd.DataFrame(prediction_rows),
        tuning_df=pd.concat(tuning_frames, ignore_index=True),
        inner_cv_df=pd.DataFrame(inner_rows),
        importance_by_model_df=pd.DataFrame(importance_rows),
        inner_feature_df=pd.DataFrame(inner_feature_rows),
    )
