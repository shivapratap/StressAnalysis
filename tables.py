#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tables.py
==========

Builds every table needed for the Results section from the dict
returned by `experiments.run_experiment()`:

  Table 4  -- build_table4()
              Macro-F1 (mean, 95% bootstrap CI) for every (model, window)
              combination, including the Dummy baseline.

  Table 5  -- build_table5()
              Leave-one-modality-out ablation at the 1-minute window
              (RF): Full vs No-X macro-F1, Cohen's d, Holm-adjusted
              Wilcoxon p, for all five modalities.

  Table 6a -- build_table6a()
              Friedman test across the six temporal windows, per
              classifier.

  Table 6b -- build_table6b()
              Wilcoxon signed-rank comparisons of each window against a
              reference window (default: 5-minute), Holm-corrected,
              with Cohen's d and bootstrap CI of the mean difference.

  Table 7  -- build_table7()
              Between-classifier Friedman + Nemenyi at the 1-minute
              window, for both the Full and No-ACC pipelines.

  Feature-selection tables -- build_foldwise_selected_features_table(),
              build_one_minute_consensus_features_table(),
              build_within_window_feature_stability_table(),
              build_modality_composition_table(),
              build_feature_drift_table(), jaccard_stability_matrix(),
              importance_shift_by_modality()
              These answer the reviewer questions about which features
              are selected, how stable that selection is across LOSO
              folds, and how the modality composition of the selected
              features evolves across window lengths.

Every function takes the `results` dict produced by
`experiments.run_experiment()` (or its "full"/"ablation" sub-dicts) and
returns a pandas.DataFrame. Saving to disk is handled by run_all.py, not
here, so these functions can also be used interactively/in notebooks.
"""

from __future__ import annotations

from itertools import product
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests

from core_pipeline import (
    LOSOResult,
    MODEL_DISPLAY,
    PRIMARY_MODELS,
    bootstrap_diff_ci,
    cohens_d_paired,
    format_ci,
    infer_channel_and_modality,
    infer_feature_family,
    paired_f1,
)
from experiments import WINDOW_ORDER


# ============================================================
# SMALL HELPERS
# ============================================================

def validate_paired_subjects(
    result_a: LOSOResult,
    result_b: LOSOResult,
    model: str,
    label_a: str = "first result",
    label_b: str = "second result",
) -> None:
    """
    Confirm that two LOSOResult objects contain exactly the same
    subjects for a paired statistical comparison.

    Parameters
    ----------
    result_a, result_b : LOSOResult
        Results being compared.
    model : str
        Model key, for example "rf", "svm", "logreg", or "xgb".
    label_a, label_b : str
        Human-readable labels used in error messages.

    Raises
    ------
    KeyError
        If the requested model is absent from either result.
    ValueError
        If the subject sets differ.
    """
    if model not in result_a.subject_scores:
        raise KeyError(
            f"Model '{model}' is missing from {label_a}."
        )

    if model not in result_b.subject_scores:
        raise KeyError(
            f"Model '{model}' is missing from {label_b}."
        )

    subjects_a = set(result_a.subject_scores[model].keys())
    subjects_b = set(result_b.subject_scores[model].keys())

    if subjects_a != subjects_b:
        missing_from_b = sorted(
            subjects_a - subjects_b,
            key=lambda x: str(x),
        )
        missing_from_a = sorted(
            subjects_b - subjects_a,
            key=lambda x: str(x),
        )

        raise ValueError(
            f"Subject mismatch for paired comparison using model "
            f"'{model}'. "
            f"Subjects present in {label_a} but missing from {label_b}: "
            f"{missing_from_b}. "
            f"Subjects present in {label_b} but missing from {label_a}: "
            f"{missing_from_a}."
        )


def validate_subjects_across_models(
    result: LOSOResult,
    models: List[str],
    label: str = "result",
) -> None:
    """
    Confirm that every requested model has an identical subject set
    within a single LOSOResult.

    This supports between-classifier comparisons (e.g. Table 7), where
    all classifiers must be evaluated on exactly the same 20 subjects
    for the Friedman/Nemenyi tests to form valid repeated-measures
    blocks.

    Parameters
    ----------
    result : LOSOResult
        A single result containing ``subject_scores`` for multiple
        models.
    models : list of str
        Model keys expected to share an identical subject set.
    label : str
        Human-readable label used in error messages, for example a
        pipeline name such as "Full" or "No-ACC".

    Raises
    ------
    KeyError
        If any requested model is absent from ``result``.
    ValueError
        If the subject sets differ between any two models.
    """
    missing_models = [m for m in models if m not in result.subject_scores]
    if missing_models:
        raise KeyError(
            f"Model(s) {missing_models} are missing from '{label}'."
        )

    reference_model = models[0]
    reference_subjects = set(result.subject_scores[reference_model].keys())

    for model in models[1:]:
        subjects = set(result.subject_scores[model].keys())
        if subjects != reference_subjects:
            missing_from_model = sorted(
                reference_subjects - subjects, key=lambda x: str(x)
            )
            extra_in_model = sorted(
                subjects - reference_subjects, key=lambda x: str(x)
            )
            raise ValueError(
                f"Subject mismatch in '{label}' between models "
                f"'{reference_model}' and '{model}'. "
                f"Subjects present in '{reference_model}' but missing "
                f"from '{model}': {missing_from_model}. "
                f"Subjects present in '{model}' but missing from "
                f"'{reference_model}': {extra_in_model}."
            )


def _fold_f1(result: LOSOResult, model: str) -> np.ndarray:
    """
    Per-subject macro-F1 scores for one model, in canonical
    subject-sorted order (see core_pipeline.paired_f1). Safe to use in
    paired tests across windows/conditions/experiments.
    """
    return paired_f1(result, model)


def _window_order(full_results: Dict[str, LOSOResult]) -> List[str]:
    """Return the windows present in `full_results`, in canonical order."""
    return [w for w in WINDOW_ORDER if w in full_results]


def _annotate_feature_df(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Add Channel, Modality, Feature_family columns to a feature table."""
    out = feature_df.copy()
    annotations = out["feature"].apply(
        lambda f: pd.Series(infer_channel_and_modality(f), index=["Channel", "Modality"])
    )
    out = pd.concat([out, annotations], axis=1)
    out["Feature_family"] = out["feature"].apply(infer_feature_family)
    return out


# ============================================================
# TABLE 4 -- CROSS-WINDOW PERFORMANCE
# ============================================================

def build_table4(
    full_results: Dict[str, LOSOResult],
    models: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Table 4: macro-F1 (mean, 95% CI) for every (model, window).

    Returns a long-format DataFrame with one row per (model, window):
      Model, Window, f1_mean, f1_ci_lo, f1_ci_hi, f1_formatted, best_window

    `best_window` is True for the window with the highest f1_mean for
    that model (excluding "Dummy", which is reported for reference but
    is not a candidate for "best").
    """
    if models is None:
        models = list(MODEL_DISPLAY.keys())  # includes "dummy"

    windows = _window_order(full_results)
    rows = []
    for model in models:
        for win in windows:
            result = full_results[win]
            if model not in result.summary_df["model"].values:
                continue
            row = result.summary_df.set_index("model").loc[model]
            rows.append({
                "Model": MODEL_DISPLAY.get(model, model.upper()),
                "model_key": model,
                "Window": win,
                "f1_mean": row["f1_mean"],
                "f1_ci_lo": row["f1_ci"][0],
                "f1_ci_hi": row["f1_ci"][1],
                "f1_formatted": format_ci(row["f1_mean"], row["f1_ci"]),
            })

    df = pd.DataFrame(rows)

    # Flag the best window per (non-Dummy) model.
    df["best_window"] = False
    for model in df["model_key"].unique():
        if model == "dummy":
            continue
        mask = df["model_key"] == model
        best_idx = df.loc[mask, "f1_mean"].idxmax()
        df.loc[best_idx, "best_window"] = True

    return df


def pivot_table4(table4_df: pd.DataFrame, value_col: str = "f1_formatted") -> pd.DataFrame:
    """Pivot Table 4 into the manuscript layout: rows=Model, columns=Window."""
    windows = _window_order({w: None for w in table4_df["Window"].unique()})
    return table4_df.pivot(index="Model", columns="Window", values=value_col).reindex(
        columns=[w for w in windows if w in table4_df["Window"].unique()]
    )

def safe_paired_wilcoxon(
    a,
    b,
    zero_method: str = "pratt",
):
    """
    Run a paired two-sided Wilcoxon signed-rank test safely.

    This helper explicitly handles the case where the two paired score
    vectors are identical. SciPy may otherwise return an undefined
    p-value when every paired difference is zero.

    Parameters
    ----------
    a, b : array-like
        Paired observations in the same subject order.
    zero_method : str, default="pratt"
        Method used by scipy.stats.wilcoxon for zero differences.
        "pratt" retains zero-difference pairs when calculating ranks,
        while excluding their ranks from the test statistic.

    Returns
    -------
    dict
        Contains:
        - statistic
        - p_value
        - n_pairs
        - n_nonzero_pairs
        - n_zero_pairs
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if a.shape != b.shape:
        raise ValueError(
            f"Paired Wilcoxon inputs must have identical shapes. "
            f"Received {a.shape} and {b.shape}."
        )

    if a.ndim != 1:
        raise ValueError(
            "Paired Wilcoxon inputs must be one-dimensional."
        )

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(
            "Paired Wilcoxon inputs contain NaN or infinite values."
        )

    diff = a - b
    n_pairs = len(diff)
    n_nonzero = int(np.count_nonzero(~np.isclose(diff, 0.0)))
    n_zero = n_pairs - n_nonzero

    # When every paired difference is zero, the correct interpretation
    # is no evidence of a difference. Return p=1 explicitly.
    if n_nonzero == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "n_pairs": n_pairs,
            "n_nonzero_pairs": 0,
            "n_zero_pairs": n_zero,
        }

    statistic, p_value = wilcoxon(
        a,
        b,
        zero_method=zero_method,
        alternative="two-sided",
    )

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "n_pairs": n_pairs,
        "n_nonzero_pairs": n_nonzero,
        "n_zero_pairs": n_zero,
    }

# ============================================================
# TABLE 5 -- MODALITY ABLATION (RF, 1-MIN WINDOW)
# ============================================================
def build_table5(
    ablation_results: Dict[str, LOSOResult],
) -> pd.DataFrame:
    """
    Build Table 5 for the targeted accelerometer contribution analysis
    at the 1-minute window using Random Forest.

    The following paired comparisons are evaluated:

    - Full vs No-ACC
    - Full vs ACC-only

    For each comparison, the function:

    1. verifies that both LOSO results contain exactly the same subjects;
    2. aligns subject-level macro-F1 scores in canonical subject order;
    3. runs a safe paired, two-sided Wilcoxon signed-rank test;
    4. calculates paired Cohen's d;
    5. calculates a bootstrap confidence interval for the mean paired
       macro-F1 difference;
    6. applies Holm correction across the two comparisons.

    Parameters
    ----------
    ablation_results : dict of str to LOSOResult
        Dictionary containing the ``Full``, ``No-ACC``, and
        ``ACC-only`` LOSO results for the same experiment and temporal
        window.

    Returns
    -------
    pandas.DataFrame
        One row per comparison with mean macro-F1 values, paired
        differences, effect sizes, confidence intervals, Wilcoxon
        statistics, pair counts, Holm-adjusted p-values, and
        significance indicators.

    Notes
    -----
    ``Delta_F1`` is calculated as:

        Full macro-F1 - comparison-condition macro-F1

    Therefore:

    - a positive value indicates that Full performed better;
    - a negative value indicates that the comparison condition
      performed better.

    The Wilcoxon helper explicitly returns p=1.0 when all paired
    differences are zero.
    """
    required_conditions = {"Full", "No-ACC", "ACC-only"}
    missing_conditions = required_conditions - set(ablation_results)

    if missing_conditions:
        raise KeyError(
            "Missing required accelerometer-analysis conditions: "
            f"{sorted(missing_conditions)}"
        )

    model = "rf"
    full_result = ablation_results["Full"]
    full_f1 = _fold_f1(full_result, model)

    comparison_conditions = ["No-ACC", "ACC-only"]
    rows = []

    for condition in comparison_conditions:
        condition_result = ablation_results[condition]

        validate_paired_subjects(
            full_result,
            condition_result,
            model=model,
            label_a="Full",
            label_b=condition,
        )

        condition_f1 = _fold_f1(
            condition_result,
            model,
        )

        wilcox = safe_paired_wilcoxon(
            full_f1,
            condition_f1,
        )

        d = cohens_d_paired(
            full_f1,
            condition_f1,
        )

        ci_lo, ci_hi = bootstrap_diff_ci(
            full_f1,
            condition_f1,
        )

        rows.append({
            "Comparison": f"Full vs {condition}",
            "Condition": condition,
            "Model": MODEL_DISPLAY.get(model, model.upper()),
            "Full_F1": float(full_f1.mean()),
            "Condition_F1": float(condition_f1.mean()),
            "Delta_F1": float(
                full_f1.mean() - condition_f1.mean()
            ),
            "Cohen_d": float(d),
            "CI_diff_lo": float(ci_lo),
            "CI_diff_hi": float(ci_hi),
            "wilcoxon_statistic": wilcox["statistic"],
            "p_value": wilcox["p_value"],
            "n_pairs": wilcox["n_pairs"],
            "n_nonzero_pairs": wilcox["n_nonzero_pairs"],
            "n_zero_pairs": wilcox["n_zero_pairs"],
        })

    df = pd.DataFrame(rows)

    reject, p_adj, _, _ = multipletests(
        df["p_value"].to_numpy(dtype=float),
        method="holm",
    )

    df["p_adj"] = p_adj
    df["significant"] = reject

    return df

# ============================================================
# TABLE 6a -- FRIEDMAN ACROSS WINDOWS (PER CLASSIFIER)
# ============================================================
def build_table6a(
    full_results: Dict[str, LOSOResult],
    models: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Build Table 6a by testing whether subject-level macro-F1 differs
    across temporal windows for each classifier.

    A separate Friedman test is run for every classifier. Subjects are
    treated as repeated-measures blocks and temporal windows are treated
    as conditions.

    Before testing, the function verifies that:

    1. at least three temporal windows are available;
    2. every requested model is present in every window;
    3. every window contains exactly the same subject identifiers;
    4. the resulting subject-level score arrays have equal lengths.

    Parameters
    ----------
    full_results : dict of str to LOSOResult
        Mapping from temporal-window labels to Full-model LOSO results.
    models : list of str or None, default=None
        Model keys to test. If None, ``PRIMARY_MODELS`` is used.

    Returns
    -------
    pandas.DataFrame
        One row per classifier with:

        - ``Model``: display name;
        - ``n_windows``: number of temporal windows included;
        - ``n_subjects``: number of paired subjects;
        - ``chi_square``: Friedman chi-square statistic;
        - ``p_value``: unadjusted Friedman p-value.

    Notes
    -----
    The Friedman test is an omnibus repeated-measures test. A
    statistically significant result indicates that at least one
    temporal window differs from another, but does not identify which
    windows differ. Pairwise Wilcoxon comparisons are reported
    separately in Table 6b.
    """
    if models is None:
        models = PRIMARY_MODELS

    windows = _window_order(full_results)

    if len(windows) < 3:
        raise ValueError(
            "The Friedman test requires at least three temporal "
            f"windows, but only {len(windows)} were provided: {windows}."
        )

    reference_window = windows[0]
    reference_result = full_results[reference_window]

    rows = []

    for model in models:
        if model not in reference_result.subject_scores:
            raise KeyError(
                f"Model '{model}' is missing from window "
                f"'{reference_window}'."
            )

        for window in windows[1:]:
            validate_paired_subjects(
                reference_result,
                full_results[window],
                model=model,
                label_a=reference_window,
                label_b=window,
            )

        score_lists = [
            _fold_f1(full_results[window], model)
            for window in windows
        ]

        score_lengths = {
            window: len(scores)
            for window, scores in zip(windows, score_lists)
        }

        if len(set(score_lengths.values())) != 1:
            raise ValueError(
                f"Model '{model}' has unequal subject counts across "
                f"windows: {score_lengths}"
            )

        statistic, p_value = friedmanchisquare(*score_lists)

        rows.append({
            "Model": MODEL_DISPLAY.get(model, model.upper()),
            "n_windows": len(windows),
            "n_subjects": len(score_lists[0]),
            "chi_square": float(statistic),
            "p_value": float(p_value),
        })

    return pd.DataFrame(rows)


# ============================================================
# TABLE 6b -- WILCOXON WINDOW COMPARISONS VS A REFERENCE WINDOW
# ============================================================
def build_table6b(
    full_results: Dict[str, LOSOResult],
    models: Optional[List[str]] = None,
    reference_window: Optional[str] = None,
) -> pd.DataFrame:
    """
    Build Table 6b by comparing each temporal window against a reference
    window for every classifier.

    By default, the longest available window is used as the reference
    condition, typically the 5-minute window. Each comparison uses
    subject-level paired macro-F1 scores.

    For every classifier and comparison, the function:

    1. verifies that the reference and comparison results contain
       exactly the same subjects;
    2. aligns the subject-level scores in canonical subject order;
    3. performs a safe two-sided paired Wilcoxon signed-rank test;
    4. calculates paired Cohen's d;
    5. calculates a bootstrap confidence interval for the mean paired
       difference;
    6. applies Holm correction across all reference-window comparisons
       within that classifier.

    Parameters
    ----------
    full_results : dict of str to LOSOResult
        Mapping from temporal-window labels to Full-model LOSO results.
    models : list of str or None, default=None
        Model keys to analyse. If None, ``PRIMARY_MODELS`` is used.
    reference_window : str or None, default=None
        Window used as the reference condition. If None, the longest
        available window in canonical order is used.

    Returns
    -------
    pandas.DataFrame
        One row per classifier and window comparison with:

        - ``Model``;
        - ``Reference_window``;
        - ``Comparison_window``;
        - ``Comparison``;
        - ``Reference_F1``;
        - ``Comparison_F1``;
        - ``Mean_diff``;
        - bootstrap confidence interval;
        - paired Cohen's d;
        - Wilcoxon statistic and p-value;
        - total, non-zero, and zero-difference pair counts;
        - Holm-adjusted p-value;
        - significance indicator.

    Notes
    -----
    ``Mean_diff`` is calculated as:

        mean(reference window) - mean(comparison window)

    Therefore:

    - a positive value indicates that the reference window performed
      better;
    - a negative value indicates that the comparison window performed
      better.

    The Wilcoxon helper uses the configured handling of zero
    differences and explicitly returns p=1.0 when all paired
    differences are zero.
    """
    if models is None:
        models = PRIMARY_MODELS

    windows = _window_order(full_results)

    if len(windows) < 2:
        raise ValueError(
            "At least two temporal windows are required for pairwise "
            f"comparison, but only {len(windows)} were provided: "
            f"{windows}."
        )

    if reference_window is None:
        reference_window = windows[-1]

    if reference_window not in full_results:
        raise KeyError(
            f"Reference window '{reference_window}' is not present in "
            f"full_results. Available windows: {windows}"
        )

    other_windows = [
        window
        for window in windows
        if window != reference_window
    ]

    if not other_windows:
        raise ValueError(
            "No non-reference windows are available for comparison."
        )

    rows = []

    for model in models:
        reference_result = full_results[reference_window]

        if model not in reference_result.subject_scores:
            raise KeyError(
                f"Model '{model}' is missing from reference window "
                f"'{reference_window}'."
            )

        ref_scores = _fold_f1(
            reference_result,
            model,
        )

        model_rows = []

        for window in other_windows:
            comparison_result = full_results[window]

            validate_paired_subjects(
                reference_result,
                comparison_result,
                model=model,
                label_a=reference_window,
                label_b=window,
            )

            other_scores = _fold_f1(
                comparison_result,
                model,
            )

            wilcox = safe_paired_wilcoxon(
                ref_scores,
                other_scores,
            )

            d = cohens_d_paired(
                ref_scores,
                other_scores,
            )

            ci_lo, ci_hi = bootstrap_diff_ci(
                ref_scores,
                other_scores,
            )

            model_rows.append({
                "Model": MODEL_DISPLAY.get(model, model.upper()),
                "Reference_window": reference_window,
                "Comparison_window": window,
                "Comparison": f"{reference_window} vs {window}",
                "Reference_F1": float(ref_scores.mean()),
                "Comparison_F1": float(other_scores.mean()),
                "Mean_diff": float(
                    ref_scores.mean() - other_scores.mean()
                ),
                "CI_diff_lo": float(ci_lo),
                "CI_diff_hi": float(ci_hi),
                "Cohen_d": float(d),
                "wilcoxon_statistic": wilcox["statistic"],
                "p_value": wilcox["p_value"],
                "n_pairs": wilcox["n_pairs"],
                "n_nonzero_pairs": wilcox["n_nonzero_pairs"],
                "n_zero_pairs": wilcox["n_zero_pairs"],
            })

        p_values = np.asarray(
            [row["p_value"] for row in model_rows],
            dtype=float,
        )

        if not np.isfinite(p_values).all():
            raise ValueError(
                f"Non-finite Wilcoxon p-values were produced for model "
                f"'{model}': {p_values.tolist()}"
            )

        reject, p_adj, _, _ = multipletests(
            p_values,
            method="holm",
        )

        for row, adjusted_p, significant in zip(
            model_rows,
            p_adj,
            reject,
        ):
            row["p_adj"] = float(adjusted_p)
            row["significant"] = bool(significant)

        rows.extend(model_rows)

    return pd.DataFrame(rows)


# ============================================================
# TABLE 7 -- BETWEEN-CLASSIFIER FRIEDMAN/NEMENYI AT 1-MIN
# ============================================================
def build_table7(
    ablation_results: Dict[str, LOSOResult],
    models: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Build Table 7 by comparing classifier performance within each
    1-minute analysis pipeline.

    The following pipelines are evaluated:

    - Full
    - No-ACC
    - ACC-only

    For each pipeline, subject-level macro-F1 scores from the requested
    classifiers are compared using a Friedman test, with subjects
    treated as repeated-measures blocks and classifiers treated as
    conditions.

    A Nemenyi post-hoc test is then computed. The minimum off-diagonal
    Nemenyi p-value is reported as a compact indication of whether any
    classifier pair differs within that pipeline.

    Before testing, the function verifies that:

    1. every required pipeline is present;
    2. at least three classifiers are requested;
    3. every requested classifier is available in each pipeline;
    4. all classifiers within a pipeline contain exactly the same
       subject identifiers;
    5. the resulting score vectors have equal lengths.

    Parameters
    ----------
    ablation_results : dict of str to LOSOResult
        Dictionary containing ``Full``, ``No-ACC``, and ``ACC-only``
        LOSO results for the same experiment and 1-minute window.
    models : list of str or None, default=None
        Model keys to compare. If None, ``PRIMARY_MODELS`` is used.

    Returns
    -------
    pandas.DataFrame
        One row per pipeline with:

        - ``Pipeline``;
        - ``n_models``;
        - ``n_subjects``;
        - ``chi_square``;
        - ``p_value``;
        - ``min_nemenyi_p``;
        - ``nemenyi_significant`` indicating whether the minimum
          pairwise Nemenyi p-value is below 0.05.

    Notes
    -----
    The Friedman test is the omnibus test. The Nemenyi post-hoc test is
    descriptive here, and only the minimum off-diagonal p-value is
    retained in this compact table. The complete Nemenyi matrix should
    be exported separately if specific classifier-pair comparisons are
    discussed in the manuscript.
    """
    if models is None:
        models = PRIMARY_MODELS

    pipelines = ["Full", "No-ACC", "ACC-only"]

    missing_pipelines = [
        pipeline
        for pipeline in pipelines
        if pipeline not in ablation_results
    ]

    if missing_pipelines:
        raise KeyError(
            "Missing required analysis pipelines: "
            f"{missing_pipelines}"
        )

    if len(models) < 3:
        raise ValueError(
            "The Friedman test requires at least three classifiers, "
            f"but only {len(models)} were provided: {models}."
        )

    rows = []

    for pipeline in pipelines:
        result = ablation_results[pipeline]

        validate_subjects_across_models(
            result,
            models,
            label=pipeline,
        )

        score_columns = {}

        for model in models:
            if model not in result.subject_scores:
                raise KeyError(
                    f"Model '{model}' is missing from pipeline "
                    f"'{pipeline}'."
                )

            score_columns[
                MODEL_DISPLAY.get(model, model.upper())
            ] = _fold_f1(
                result,
                model,
            )

        score_matrix = pd.DataFrame(score_columns)

        if score_matrix.empty:
            raise ValueError(
                f"No subject-level scores were available for pipeline "
                f"'{pipeline}'."
            )

        if score_matrix.isnull().any().any():
            raise ValueError(
                f"Missing subject-level scores were found in pipeline "
                f"'{pipeline}'."
            )

        if not np.isfinite(score_matrix.to_numpy(dtype=float)).all():
            raise ValueError(
                f"Non-finite subject-level scores were found in "
                f"pipeline '{pipeline}'."
            )

        score_lengths = {
            column: score_matrix[column].shape[0]
            for column in score_matrix.columns
        }

        if len(set(score_lengths.values())) != 1:
            raise ValueError(
                f"Unequal subject counts across classifiers in pipeline "
                f"'{pipeline}': {score_lengths}"
            )

        statistic, p_value = friedmanchisquare(
            *[
                score_matrix[column].to_numpy(dtype=float)
                for column in score_matrix.columns
            ]
        )

        nemenyi_matrix = sp.posthoc_nemenyi_friedman(
            score_matrix
        )

        if nemenyi_matrix.shape[0] != len(models):
            raise ValueError(
                f"Unexpected Nemenyi matrix shape for pipeline "
                f"'{pipeline}': {nemenyi_matrix.shape}"
            )

        off_diagonal_mask = ~np.eye(
            len(nemenyi_matrix),
            dtype=bool,
        )

        off_diagonal_values = nemenyi_matrix.to_numpy(dtype=float)[
            off_diagonal_mask
        ]

        finite_off_diagonal = off_diagonal_values[
            np.isfinite(off_diagonal_values)
        ]

        min_nemenyi_p = (
            float(finite_off_diagonal.min())
            if finite_off_diagonal.size
            else np.nan
        )

        rows.append({
            "Pipeline": pipeline,
            "n_models": len(models),
            "n_subjects": int(score_matrix.shape[0]),
            "chi_square": float(statistic),
            "p_value": float(p_value),
            "min_nemenyi_p": min_nemenyi_p,
            "nemenyi_significant": (
                bool(min_nemenyi_p < 0.05)
                if np.isfinite(min_nemenyi_p)
                else False
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# FEATURE-SELECTION-FREQUENCY TABLES
# ============================================================

def build_foldwise_selected_features_table(
    full_results: Dict[str, LOSOResult],
    experiment_name: str = "Experiment",
) -> pd.DataFrame:
    """
    Long-format table: one row per (window, LOSO fold, selected
    feature), with channel/modality/feature-family annotations.

    Answers: "do the features selected in each LOSO round remain the
    same for a given window?"
    """
    rows = []
    for window in _window_order(full_results):
        fold_df = full_results[window].fold_feature_df.copy()
        fold_df["Experiment"] = experiment_name
        fold_df["Window"] = window
        rows.append(fold_df)

    out = pd.concat(rows, ignore_index=True)
    out = _annotate_feature_df(out)

    preferred = [
    "Experiment",
    "Window",
    "fold",
    "heldout_subject",
    "feature",
    "Channel",
    "Modality",
    "Feature_family",
    "feature_rank_within_fold",
    "anova_f_score",
    "anova_p_value",
    "k_selected",
    "n_features_after_variance_filter",
    "n_features_after_correlation_filter",
    "correlation_threshold",
    ]
    existing = [c for c in preferred if c in out.columns]
    remaining = [c for c in out.columns if c not in existing]
    return out[existing + remaining]


def build_one_minute_consensus_features_table(
    full_results: Dict[str, LOSOResult],
    experiment_name: str = "Experiment",
    threshold: float = 0.5,
    window: str = "1min",
) -> pd.DataFrame:
    """
    For the 1-minute window, list every feature selected in at least
    `threshold` fraction of LOSO folds ("consensus" features), with
    channel/modality/feature-family annotations and exact selection
    frequency. This is the direct answer to "which features were
    selected overall for the 1-minute window".
    """
    feature_df = full_results[window].feature_df.copy()
    feature_df["Experiment"] = experiment_name
    feature_df["Window"] = window
    feature_df = _annotate_feature_df(feature_df)

    consensus = feature_df[feature_df["frequency"] >= threshold].copy()
    consensus = consensus.sort_values(
        ["frequency", "feature"], ascending=[False, True]
    )

    preferred = [
        "Experiment", "Window", "feature", "Channel", "Modality",
        "Feature_family", "selected_in_n_folds", "n_folds", "frequency",
    ]
    existing = [c for c in preferred if c in consensus.columns]
    remaining = [c for c in consensus.columns if c not in existing]
    return consensus[existing + remaining]


def build_within_window_feature_stability_table(
    full_results: Dict[str, LOSOResult],
    experiment_name: str = "Experiment",
    consensus_threshold: float = 0.5,
    stable_threshold: float = 0.75,
) -> pd.DataFrame:
    """
    Per-window summary of how stable the selected-feature set is across
    the 20 LOSO folds: number of unique features ever selected, number
    of consensus (>=50%) / stable (>=75%) / universal (100%) features,
    and the mean pairwise Jaccard similarity across folds.
    """
    rows = []
    for window in _window_order(full_results):
        result = full_results[window]
        feature_df = result.feature_df
        rows.append({
            "Experiment": experiment_name,
            "Window": window,
            "n_folds": result.n_folds,
            "Unique_selected_features": feature_df["feature"].nunique(),
            f"Consensus_features_ge_{int(consensus_threshold * 100)}pct":
                int((feature_df["frequency"] >= consensus_threshold).sum()),
            f"Stable_features_ge_{int(stable_threshold * 100)}pct":
                int((feature_df["frequency"] >= stable_threshold).sum()),
            "Universal_features_100pct":
                int((feature_df["frequency"] >= 1.0).sum()),
            "Mean_pairwise_Jaccard_across_folds": result.stability,
        })
    return pd.DataFrame(rows)


def build_modality_composition_table(
    full_results: Dict[str, LOSOResult],
    experiment_name: str = "Experiment",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    For each window, the modality composition of the consensus
    (>=threshold) selected-feature set: counts and proportions per
    modality (Accelerometer, HR, SpO2, EDA, Skin temperature).
    """
    rows = []
    for window in _window_order(full_results):
        feature_df = _annotate_feature_df(full_results[window].feature_df)
        consensus = feature_df[feature_df["frequency"] >= threshold]
        total = len(consensus)
        counts = consensus["Modality"].value_counts().to_dict()

        row = {
            "Experiment": experiment_name,
            "Window": window,
            "Total_consensus_features": total,
        }
        for modality in (
            "Accelerometer", "Heart rate", "Oxygen saturation",
            "Electrodermal activity", "Skin temperature",
        ):
            n = counts.get(modality, 0)
            row[f"{modality}_n"] = n
            row[f"{modality}_prop"] = (n / total) if total else 0.0
        rows.append(row)

    return pd.DataFrame(rows)


def build_feature_drift_table(full_results: Dict[str, LOSOResult]) -> pd.DataFrame:
    """
    Wide table: rows = features, columns = window labels, values =
    selection frequency. Adds `drift_range` (max - min frequency across
    windows) and `peak_window` (window of maximum frequency), sorted by
    drift_range descending -- the most window-dependent features first.
    """
    windows = _window_order(full_results)
    freqs = {
        w: full_results[w].feature_df.set_index("feature")["frequency"]
        for w in windows
    }
    drift_df = pd.DataFrame(freqs).fillna(0.0)
    drift_df["drift_range"] = drift_df.max(axis=1) - drift_df.min(axis=1)
    drift_df["peak_window"] = drift_df[windows].idxmax(axis=1)
    return drift_df.sort_values("drift_range", ascending=False)


def jaccard_stability_matrix(
    full_results: Dict[str, LOSOResult],
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Jaccard similarity of the consensus (>=threshold) selected-feature
    sets between every pair of windows -- a window x window matrix.
    """
    windows = _window_order(full_results)
    consensus_sets = {
        w: set(full_results[w].feature_df.loc[
            full_results[w].feature_df["frequency"] >= threshold, "feature"
        ])
        for w in windows
    }

    n = len(windows)
    matrix = np.zeros((n, n))
    for i, j in product(range(n), range(n)):
        a, b = consensus_sets[windows[i]], consensus_sets[windows[j]]
        matrix[i, j] = len(a & b) / len(a | b) if (a | b) else 0.0

    return pd.DataFrame(matrix, index=windows, columns=windows)


def importance_shift_by_modality(full_results: Dict[str, LOSOResult]) -> pd.DataFrame:
    """
    Mean model-derived feature importance, aggregated by modality, at
    each window length. Rows = windows, columns = modalities.
    """
    windows = _window_order(full_results)
    rows = []
    for w in windows:
        imp_df = _annotate_feature_df(full_results[w].importance_df)
        row = {"Window": w}
        for modality, group in imp_df.groupby("Modality"):
            row[modality] = group["importance_mean"].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("Window").fillna(0.0)