#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiments.py
==============

Experiment orchestration for the nested leave-one-subject-out (LOSO)
stress-state classification pipeline.

This module coordinates the analyses for:

- E1: four-class classification
  (Relaxation, Physical, Cognitive, Emotional)
- E2: three-class classification
  (Physical, Cognitive, Emotional; Relaxation removed)

The underlying fold-wise preprocessing and modelling are implemented in
``core_pipeline.py``. This module does not perform feature scaling,
variance filtering, correlation pruning, feature selection, tuning, or
classification itself. Instead, it defines which datasets and analysis
conditions are run and passes the corresponding configuration to
``run_loso_experiment()``.

Input feature space
-------------------
Each temporal-window CSV is expected to contain:

- ``Subject``
- ``Stress Stage``
- the same 567 candidate feature columns

The 567 candidates correspond to 81 extracted features across seven
signal channels: Acc-1, Acc-2, Acc-3, EDA, HR, SpO2, and Temp.

All data-dependent preprocessing is performed inside each outer LOSO
training fold by ``core_pipeline.run_loso_experiment()``:

1. standardisation;
2. exact zero-variance removal;
3. Pearson-correlation redundancy pruning;
4. ANOVA F-score SelectKBest;
5. optional group-aware inner hyperparameter tuning;
6. final model fitting and held-out-subject evaluation.

Analysis groups
---------------
For each experiment, two groups of runs are produced.

1. Full cross-window analysis
   The complete 567-feature candidate pool is evaluated at each temporal
   window: 30 s, 1 min, 2 min, 3 min, 4 min, and 5 min. LR, RF, SVM,
   XGB, and a majority-class Dummy baseline are run. These outputs feed
   the main cross-window performance table, the temporal-window figure,
   paired window-comparison statistics, confusion matrices, subject-wise
   heatmaps, and feature-selection stability analyses.

2. Targeted accelerometer contribution analysis
   At the focal 1-minute window, three conditions are compared:

   - ``Full``: all modalities;
   - ``No-ACC``: all accelerometer-derived features removed;
   - ``ACC-only``: only accelerometer-derived features retained.

   The same fold-wise preprocessing and model-training pipeline is
   re-fitted independently for every condition. This design assesses
   whether one-minute discrimination is sustained without acceleration
   and whether acceleration alone is sufficient.

Typical usage
-------------

    from experiments import WINDOW_FILES, run_experiment

    results_e1 = run_experiment(
        experiment_name="E1_four_class",
        window_files=WINDOW_FILES,
        drop_relaxation=False,
        class_labels=[
            "Relaxation", "Physical", "Cognitive", "Emotional"
        ],
        k=10,
        tune=True,
        corr_threshold=0.95,
    )
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from core_pipeline import (
    ALL_MODELS,
    PRIMARY_MODELS,
    LOSOResult,
    filter_modality,
    keep_only_modality,
    run_loso_experiment,
)


# ============================================================
# 1. WINDOW DEFINITIONS AND INPUT FILES
# ============================================================

WINDOW_ORDER: List[str] = ["30s", "1min", "2min", "3min", "4min", "5min"]

# Each file must contain Subject, Stress Stage, and the same 567 feature
# columns. Relative paths are resolved from the working directory used
# to launch the analysis, typically the project directory containing
# run_all.py and the six CSV files.


# Select the input feature configuration here.
#
# Valid values:
#   "567" -> 81 features x 7 channels
#   "245" -> 35 features x 7 channels
#
# Change only this value when switching datasets.
# FEATURE_SET = "567"
FEATURE_SET = "245"

FEATURE_SET_CONFIGS = {
    "567": {
        "data_dir": Path.cwd() / "data_567features",
        "expected_feature_count": 567,
    },
    "245": {
        "data_dir": Path.cwd() / "data_245features",
        "expected_feature_count": 245,
    },
}

if FEATURE_SET not in FEATURE_SET_CONFIGS:
    raise ValueError(
        f"Unsupported FEATURE_SET={FEATURE_SET!r}. "
        f"Choose one of {sorted(FEATURE_SET_CONFIGS)}."
    )

ACTIVE_FEATURE_CONFIG = FEATURE_SET_CONFIGS[FEATURE_SET]

DATA_DIR: Path = ACTIVE_FEATURE_CONFIG["data_dir"]

EXPECTED_FEATURE_COUNT: int = ACTIVE_FEATURE_CONFIG[
    "expected_feature_count"
]

# Both folders are expected to use the same filenames.
WINDOW_FILES: Dict[str, Path] = {
    "30s":  DATA_DIR / "data_30s.csv",
    "1min": DATA_DIR / "data_1min.csv",
    "2min": DATA_DIR / "data_2min.csv",
    "3min": DATA_DIR / "data_3min.csv",
    "4min": DATA_DIR / "data_4min.csv",
    "5min": DATA_DIR / "data_5min.csv",
}



# The 1-minute window is the focal window for the targeted
# accelerometer contribution analysis, the subject-level heatmap, and
# the main confusion-matrix figure.
ABLATION_WINDOW = "1min"

# User-facing names for the three targeted conditions.
TARGETED_CONDITIONS: List[str] = ["Full", "No-ACC", "ACC-only"]

# Expected integer coding in the source dataset.
# Update these only if the raw "Stress Stage" coding is different.
E1_EXPECTED_STAGE_CODES = [1, 2, 4, 6]
E2_EXPECTED_STAGE_CODES = [2, 4, 6]

E1_EXPECTED_CLASS_LABELS = [
    "Relaxation",
    "Physical",
    "Cognitive",
    "Emotional",
]

E2_EXPECTED_CLASS_LABELS = [
    "Physical",
    "Cognitive",
    "Emotional",
]

# ============================================================
# 2. INPUT VALIDATION AND DATA LOADING
# ============================================================

def validate_window_files(
    window_files: Dict[str, str],
    window_order: Optional[List[str]] = None,
) -> None:
    """
    Validate that all requested temporal-window files are available.

    Parameters
    ----------
    window_files : dict
        Mapping from window label to CSV path.
    window_order : list of str or None
        Requested window order. Defaults to ``WINDOW_ORDER``.

    Raises
    ------
    KeyError
        If a requested window label is missing from ``window_files``.
    FileNotFoundError
        If a configured CSV path does not exist.
    """
    if window_order is None:
        window_order = WINDOW_ORDER

    missing_keys = [window for window in window_order if window not in window_files]
    if missing_keys:
        raise KeyError(
            "Missing temporal-window entries in window_files: "
            f"{missing_keys}"
        )

    missing_paths = [
        str(window_files[window])
        for window in window_order
        if not Path(window_files[window]).is_file()
    ]
    if missing_paths:
        raise FileNotFoundError(
            "The following configured input files do not exist: "
            + ", ".join(missing_paths)
        )


def load_window_data(
    csv_path: str,
    drop_relaxation: bool,
) -> pd.DataFrame:
    """
    Load one harmonised window CSV and validate the class coding.

    Expected source coding
    ----------------------
    E1:
        1 = Relaxation
        2 = Physical
        4 = Cognitive
        6 = Emotional

    E2:
        Relaxation rows are removed, leaving:
        2 = Physical
        4 = Cognitive
        6 = Emotional
    """
    df = pd.read_csv(csv_path)

    required_columns = {"Subject", "Stress Stage"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{csv_path} is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    # Remove Relaxation for E2.
    if drop_relaxation:
        df = df[df["Stress Stage"] != 1].reset_index(drop=True)

    observed_codes = sorted(
        df["Stress Stage"].dropna().unique().tolist()
    )

    expected_codes = (
        E2_EXPECTED_STAGE_CODES
        if drop_relaxation
        else E1_EXPECTED_STAGE_CODES
    )

    if observed_codes != expected_codes:
        raise ValueError(
            f"Unexpected Stress Stage coding in '{csv_path}'. "
            f"Expected {expected_codes}, but observed {observed_codes}. "
            "Check the source labels and class-code configuration."
        )

    return df

def validate_class_labels(
    class_labels: List[str],
    drop_relaxation: bool,
) -> None:
    """
    Confirm that human-readable class labels match the expected
    ascending Stress Stage code order used by LabelEncoder.
    """
    expected_labels = (
        E2_EXPECTED_CLASS_LABELS
        if drop_relaxation
        else E1_EXPECTED_CLASS_LABELS
    )

    if list(class_labels) != expected_labels:
        raise ValueError(
            "class_labels do not match the expected Stress Stage order. "
            f"Expected {expected_labels}, but received "
            f"{list(class_labels)}."
        )

def validate_common_feature_names(
    window_files: Dict[str, str],
    window_order: Optional[List[str]] = None,
) -> List[str]:
    """
    Confirm that all temporal windows contain identical feature names.

    The comparison is strict: both feature identity and feature order
    must match. Returning the ordered feature list makes this function
    useful as a pre-run audit.

    Parameters
    ----------
    window_files : dict
        Mapping from window label to CSV path.
    window_order : list of str or None
        Requested window order. Defaults to ``WINDOW_ORDER``.

    Returns
    -------
    list of str
        Ordered candidate-feature names shared by every window.

    Raises
    ------
    ValueError
        If feature identity or ordering differs across windows.
    """
    if window_order is None:
        window_order = WINDOW_ORDER

    validate_window_files(window_files, window_order)

    reference_window = window_order[0]
    reference_df = pd.read_csv(window_files[reference_window], nrows=0)
    reference_features = [
        col
        for col in reference_df.columns
        if col not in ("Subject", "Stress Stage")
    ]

    if len(reference_features) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"FEATURE_SET={FEATURE_SET!r} expects "
            f"{EXPECTED_FEATURE_COUNT} feature columns, but "
            f"'{reference_window}' contains {len(reference_features)}. "
            "Check FEATURE_SET, DATA_DIR, and the input files."
        )

    for window in window_order[1:]:
        current_df = pd.read_csv(window_files[window], nrows=0)
        
        current_features = [
            col
            for col in current_df.columns
            if col not in ("Subject", "Stress Stage")
        ]
        
        if len(current_features) != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"FEATURE_SET={FEATURE_SET!r} expects "
                f"{EXPECTED_FEATURE_COUNT} feature columns, but "
                f"'{window}' contains {len(current_features)}."
            )
        
        if current_features != reference_features:
            ref_set = set(reference_features)
            cur_set = set(current_features)
            missing = sorted(ref_set - cur_set)
            extra = sorted(cur_set - ref_set)
            raise ValueError(
                f"Feature columns differ between '{reference_window}' and "
                f"'{window}'. Missing from {window}: {missing[:10]}; "
                f"extra in {window}: {extra[:10]}. Feature order must also "
                "be identical."
            )

    return reference_features


# ============================================================
# 3. FULL PIPELINE ACROSS ALL TEMPORAL WINDOWS
# ============================================================

def run_full_across_windows(
    window_files: Dict[str, str],
    drop_relaxation: bool,
    class_labels: List[str],
    k=10,
    tune: bool = True,
    experiment_name: str = "Experiment",
    window_order: Optional[List[str]] = None,
    corr_threshold: Optional[float] = 0.95,
) -> Dict[str, LOSOResult]:
    """
    Run the Full multimodal pipeline at every requested window length.

    For each temporal window, all candidate features are supplied to the
    LOSO engine. Within each outer training fold, the engine performs
    scaling, zero-variance removal, correlation pruning, SelectKBest,
    optional grouped inner tuning, fitting, and evaluation.

    Parameters
    ----------
    window_files : dict
        Mapping from window labels to common-567-feature CSV paths.
    drop_relaxation : bool
        ``False`` for E1 and ``True`` for E2.
    class_labels : list of str
        Human-readable class labels in the order produced by the label
        encoder after sorting the retained Stress Stage values.
    k : int or float, default=10
        Number or proportion of post-correlation features passed to
        SelectKBest. The manuscript analysis uses a fixed ``k=10``.
    tune : bool, default=True
        Whether to run group-aware inner hyperparameter tuning.
    experiment_name : str
        Label stored in each ``LOSOResult`` and printed during execution.
    window_order : list of str or None
        Requested window order. Defaults to ``WINDOW_ORDER``.
    corr_threshold : float or None, default=0.95
        Absolute Pearson-correlation threshold used inside each LOSO
        training fold. ``None`` disables correlation pruning.

    Returns
    -------
    dict
        ``{window_label: LOSOResult}`` in the requested order.
    """
    if window_order is None:
        window_order = WINDOW_ORDER

    results: Dict[str, LOSOResult] = {}

    for window in window_order:
        csv_path = window_files[window]
        print(
            f"[{experiment_name}] Full | window={window} | "
            f"corr_threshold={corr_threshold} ..."
        )
        df = load_window_data(csv_path, drop_relaxation)

        results[window] = run_loso_experiment(
            df=df,
            k=k,
            feature_filter=None,
            tune=tune,
            models=ALL_MODELS,
            class_labels=class_labels,
            label=f"{experiment_name} / {window} / Full",
            corr_threshold=corr_threshold,
        )

    return results


# ============================================================
# 4. TARGETED ACCELEROMETER ANALYSIS AT THE FOCAL WINDOW
# ============================================================

def run_accelerometer_conditions(
    window_files: Dict[str, str],
    drop_relaxation: bool,
    class_labels: List[str],
    full_window_result: Optional[LOSOResult] = None,
    k=10,
    tune: bool = True,
    experiment_name: str = "Experiment",
    analysis_window: str = ABLATION_WINDOW,
    corr_threshold: Optional[float] = 0.95,
) -> Dict[str, LOSOResult]:
    """
    Run Full, No-ACC, and ACC-only at one focal temporal window.

    The default focal window is 1 minute. Each condition is processed
    independently so that scaling, zero-variance removal, correlation
    pruning, SelectKBest, tuning, and model fitting are re-estimated from
    the training subjects available in that condition.

    Conditions
    ----------
    Full
        All 567 candidate features from all seven channels.
    No-ACC
        All features from Acc-1, Acc-2, and Acc-3 are removed. HR, SpO2,
        EDA, and Temp features remain.
    ACC-only
        Only features from Acc-1, Acc-2, and Acc-3 are retained.

    Parameters
    ----------
    window_files : dict
        Mapping from window labels to CSV paths.
    drop_relaxation : bool
        ``False`` for E1 and ``True`` for E2.
    class_labels : list of str
        Human-readable class labels.
    full_window_result : LOSOResult or None
        Existing Full result for ``analysis_window``. When supplied, it
        is reused rather than recomputed. It should contain all primary
        models plus the Dummy baseline, as generated by
        ``run_full_across_windows()``.
    k : int or float, default=10
        SelectKBest setting used for every condition.
    tune : bool, default=True
        Whether to run group-aware inner hyperparameter tuning.
    experiment_name : str
        Experiment label.
    analysis_window : str, default="1min"
        Temporal window used for the targeted analysis.
    corr_threshold : float or None, default=0.95
        Fold-wise absolute Pearson-correlation threshold.

    Returns
    -------
    dict
        Keys ``Full``, ``No-ACC``, and ``ACC-only`` mapped to
        ``LOSOResult`` objects.

    Notes
    -----
    All four primary classifiers are run for No-ACC and ACC-only. This
    supports classifier-specific inspection and any downstream
    between-classifier comparison. The reused Full result also contains
    the Dummy baseline.
    """
    if analysis_window not in window_files:
        raise KeyError(
            f"analysis_window '{analysis_window}' is absent from window_files."
        )

    df = load_window_data(window_files[analysis_window], drop_relaxation)
    results: Dict[str, LOSOResult] = {}

    if full_window_result is not None:
        results["Full"] = full_window_result
    else:
        print(
            f"[{experiment_name}] Full | window={analysis_window} | "
            f"corr_threshold={corr_threshold} ..."
        )
        results["Full"] = run_loso_experiment(
            df=df,
            k=k,
            feature_filter=None,
            tune=tune,
            models=ALL_MODELS,
            class_labels=class_labels,
            label=f"{experiment_name} / {analysis_window} / Full",
            corr_threshold=corr_threshold,
        )

    print(
        f"[{experiment_name}] No-ACC | window={analysis_window} | "
        f"models={PRIMARY_MODELS} | corr_threshold={corr_threshold} ..."
    )
    results["No-ACC"] = run_loso_experiment(
        df=df,
        k=k,
        feature_filter=lambda data: filter_modality(data, "ACC"),
        tune=tune,
        models=PRIMARY_MODELS,
        class_labels=class_labels,
        label=f"{experiment_name} / {analysis_window} / No-ACC",
        corr_threshold=corr_threshold,
    )

    print(
        f"[{experiment_name}] ACC-only | window={analysis_window} | "
        f"models={PRIMARY_MODELS} | corr_threshold={corr_threshold} ..."
    )
    results["ACC-only"] = run_loso_experiment(
        df=df,
        k=k,
        feature_filter=lambda data: keep_only_modality(data, "ACC"),
        tune=tune,
        models=PRIMARY_MODELS,
        class_labels=class_labels,
        label=f"{experiment_name} / {analysis_window} / ACC-only",
        corr_threshold=corr_threshold,
    )

    return results


# Backward-compatible alias for older imports. The analysis is now a
# targeted Full/No-ACC/ACC-only comparison rather than a complete
# leave-one-modality-out study.
run_modality_ablations = run_accelerometer_conditions


# ============================================================
# 5. TOP-LEVEL ORCHESTRATION FOR ONE EXPERIMENT
# ============================================================

def run_experiment(
    experiment_name: str,
    window_files: Dict[str, str],
    drop_relaxation: bool,
    class_labels: List[str],
    k=10,
    tune: bool = True,
    window_order: Optional[List[str]] = None,
    ablation_window: str = ABLATION_WINDOW,
    corr_threshold: Optional[float] = 0.95,
    validate_features: bool = True,
) -> Dict[str, object]:
    """
    Run all analyses required for one experiment.

    The function performs:

    1. Full multimodal LOSO classification across all requested windows;
    2. Full, No-ACC, and ACC-only analyses at the focal window.

    Parameters
    ----------
    experiment_name : str
        Descriptive experiment name, for example ``E1_four_class``.
    window_files : dict
        Mapping from window labels to common-567-feature CSV paths.
    drop_relaxation : bool
        ``False`` for E1; ``True`` for E2.
    class_labels : list of str
        Human-readable labels aligned with encoded class order.
    k : int or float, default=10
        SelectKBest setting.
    tune : bool, default=True
        Whether to perform grouped inner hyperparameter tuning.
    window_order : list of str or None
        Requested temporal-window order. Defaults to ``WINDOW_ORDER``.
    ablation_window : str, default="1min"
        Focal window for Full/No-ACC/ACC-only comparison. The historical
        parameter name is retained for compatibility with downstream
        code; conceptually this is the targeted analysis window.
    corr_threshold : float or None, default=0.95
        Fold-wise absolute Pearson-correlation threshold.
    validate_features : bool, default=True
        If True, verify before fitting that all requested CSVs contain
        identical feature columns in identical order.

    Returns
    -------
    dict
        A dictionary containing:

        ``full``
            ``{window_label: LOSOResult}`` for the full multimodal model.
        ``ablation``
            ``{Full, No-ACC, ACC-only: LOSOResult}`` at the focal window.
            The key name is retained for compatibility with existing
            table and figure code.
        ``accelerometer_analysis``
            Alias of ``ablation`` with a more accurate descriptive name.
        ``class_labels``
            Human-readable class labels.
        ``ablation_window``
            Focal temporal window, retained for compatibility.
        ``analysis_window``
            Alias of ``ablation_window``.
        ``experiment_name``
            Experiment identifier.
        ``corr_threshold``
            Correlation-pruning threshold used in every condition.
        ``k_selected``
            SelectKBest setting.
        ``n_common_features``
            Number of validated common candidate features, or ``None``
            when validation is disabled.
    """
    if window_order is None:
        window_order = WINDOW_ORDER

    validate_window_files(window_files, window_order)
    
    validate_class_labels(
        class_labels=class_labels,
        drop_relaxation=drop_relaxation,
        )

    common_features: Optional[List[str]] = None
    if validate_features:
        common_features = validate_common_feature_names(window_files, window_order)
        print(
            f"[{experiment_name}] FEATURE_SET={FEATURE_SET}: validated "
            f"{len(common_features)} identical candidate feature columns "
            "across all requested windows."
        )

    full = run_full_across_windows(
        window_files=window_files,
        drop_relaxation=drop_relaxation,
        class_labels=class_labels,
        k=k,
        tune=tune,
        experiment_name=experiment_name,
        window_order=window_order,
        corr_threshold=corr_threshold,
    )

    accelerometer_analysis = run_accelerometer_conditions(
        window_files=window_files,
        drop_relaxation=drop_relaxation,
        class_labels=class_labels,
        full_window_result=full.get(ablation_window),
        k=k,
        tune=tune,
        experiment_name=experiment_name,
        analysis_window=ablation_window,
        corr_threshold=corr_threshold,
    )

    return {
        "full": full,
        "ablation": accelerometer_analysis,
        "accelerometer_analysis": accelerometer_analysis,
        "class_labels": class_labels,
        "ablation_window": ablation_window,
        "analysis_window": ablation_window,
        "experiment_name": experiment_name,
        "corr_threshold": corr_threshold,
        "k_selected": k,
        "n_common_features": (
            len(common_features) if common_features is not None else None
        ),
    }
