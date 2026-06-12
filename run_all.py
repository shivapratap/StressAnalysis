#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_all.py
==========

Top-level entry point for the revised stress-state classification study.

This script runs the complete analysis for:

- E1: four-class classification
  (Relaxation, Physical, Cognitive, Emotional)
- E2: three-class classification
  (Physical, Cognitive, Emotional; Relaxation removed)

The analysis starts from the six common-567-feature temporal-window CSV
files and delegates all fold-wise preprocessing and modelling to
``experiments.py`` and ``core_pipeline.py``.

Revised fold-wise processing
----------------------------
For every outer leave-one-subject-out (LOSO) fold, the current pipeline:

1. fits StandardScaler on the training subjects only;
2. removes exact zero-variance features using the training subjects only;
3. removes highly correlated features using a Pearson-correlation mask
   learned from the training subjects only;
4. applies ANOVA F-score SelectKBest using the training subjects only;
5. optionally tunes each classifier with group-aware inner cross-validation;
6. evaluates the fitted pipeline on the held-out subject.

The same procedure is independently re-fitted for the targeted
accelerometer conditions at the 1-minute window:

- Full: all modalities;
- No-ACC: accelerometer-derived features removed;
- ACC-only: accelerometer-derived features retained exclusively.

Input files
-----------
The file mapping is defined in ``experiments.WINDOW_FILES`` and should
normally point to:

- common567_30s.csv
- common567_1min.csv
- common567_2min.csv
- common567_3min.csv
- common567_4min.csv
- common567_5min.csv

Each CSV must contain ``Subject``, ``Stress Stage``, and the same 567
candidate feature columns in the same order.

Output layout
-------------
    results/
        E1_four_class/
            raw_results.joblib
            run_configuration.csv
            tables/
                table4_long.csv
                table4_wide_f1.csv
                table5_accelerometer_analysis.csv
                table6a_friedman.csv
                table6b_wilcoxon.csv
                table7_between_classifier.csv
                foldwise_selected_features.csv
                one_minute_consensus_features.csv
                within_window_feature_stability.csv
                modality_composition.csv
                feature_drift.csv
                jaccard_matrix.csv
                modality_importance_shift.csv
            figures/
                jaccard_heatmap.png
                modality_importance_shift.png
                accelerometer_analysis_bars.png

        E2_three_class/
            (same structure as E1)

        combined/
            tables/
                table4_combined.csv
                table5_combined.csv
                table6a_combined.csv
                table7_combined.csv
            figures/
                figure5_window_f1.png
                figure6_subject_heatmap_1min.png
                figure7_confusion_matrices_1min.png

Rebuilding tables and figures without re-fitting
------------------------------------------------
The LOSO and nested tuning stages are computationally expensive. After a
successful run, this script stores each experiment's result dictionary in
``raw_results.joblib``. Set ``RERUN_LOSO = False`` to reload those files
and regenerate tables and figures without re-fitting the models.

Important: whenever the preprocessing, candidate feature space,
correlation threshold, SelectKBest setting, model definitions, or input
files change, set ``RERUN_LOSO = True``. Previously saved result objects
must not be reused across materially different pipeline configurations.

Usage
-----
Run from the project directory containing the Python modules and input
CSV files:

    python run_all.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import joblib
import pandas as pd

from core_pipeline import PRIMARY_MODELS
from experiments import WINDOW_FILES, run_experiment
import figures
import tables


# ============================================================
# 1. ANALYSIS CONFIGURATION
# ============================================================

RESULTS_DIR = Path("results")

# True: run the complete LOSO + nested tuning pipeline and overwrite the
# stored raw_results.joblib files.
# False: load existing raw_results.joblib files and rebuild outputs only.
RERUN_LOSO = True

# Number of features retained by ANOVA SelectKBest after fold-wise
# variance removal and correlation pruning.
K_FEATURES = 10

# Whether LR, RF, SVM, and XGB hyperparameters are tuned using grouped
# inner cross-validation within every outer LOSO training fold.
TUNE = True

# Absolute Pearson-correlation threshold used for fold-wise redundancy
# pruning. A feature is removed when its absolute training-fold
# correlation with an earlier retained feature exceeds this value.
# Set to None to disable correlation pruning.
CORR_THRESHOLD = 0.95

# Focal window for Full, No-ACC, and ACC-only analyses and for the
# subject-level heatmap. The current study focuses on the 1-minute window.
ANALYSIS_WINDOW = "1min"

# Human-readable class labels. These must correspond to the ascending
# encoded values in the Stress Stage column after any E2 filtering.
E1_CLASS_LABELS = ["Relaxation", "Physical", "Cognitive", "Emotional"]
E2_CLASS_LABELS = ["Physical", "Cognitive", "Emotional"]


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def _ensure_dirs(*paths: Path) -> None:
    """Create every supplied directory, including missing parents."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def _get_accelerometer_results(results: Dict[str, object]) -> dict:
    """
    Return the targeted accelerometer-analysis result dictionary.

    ``experiments.run_experiment()`` exposes the current descriptive key
    ``accelerometer_analysis`` and retains ``ablation`` as a backward-
    compatible alias. This helper prefers the descriptive key but accepts
    older saved result objects when tables or figures are regenerated.
    """
    if "accelerometer_analysis" in results:
        return results["accelerometer_analysis"]
    if "ablation" in results:
        return results["ablation"]
    raise KeyError(
        "Result dictionary contains neither 'accelerometer_analysis' "
        "nor the backward-compatible 'ablation' key."
    )


def _pivot_table4_wide(table4_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert long-format Table 4 into a Model x Window macro-F1 table.

    The best temporal window for each non-Dummy model is marked with an
    asterisk. This CSV is intended for quick inspection; the long-format
    table remains the source for exact means and confidence intervals.
    """
    pivot = table4_df.pivot(index="Model", columns="Window", values="f1_mean")
    pivot = pivot.round(3).astype(object)

    best_rows = table4_df.loc[table4_df["best_window"]]
    for _, row in best_rows.iterrows():
        model = row["Model"]
        window = row["Window"]
        if model in pivot.index and window in pivot.columns:
            pivot.loc[model, window] = f"{float(pivot.loc[model, window]):.3f}*"

    return pivot


def _save_run_configuration(results: dict, exp_dir: Path) -> None:
    """
    Save the core analysis settings associated with one result object.

    This small audit file helps prevent accidental interpretation of
    outputs generated under a different candidate feature count,
    SelectKBest setting, or correlation threshold.
    """
    configuration = pd.DataFrame(
        [
            {
                "experiment_name": results.get("experiment_name"),
                "n_common_features": results.get("n_common_features"),
                "k_selected": results.get("k_selected", K_FEATURES),
                "correlation_threshold": results.get(
                    "corr_threshold", CORR_THRESHOLD
                ),
                "analysis_window": results.get(
                    "analysis_window",
                    results.get("ablation_window", ANALYSIS_WINDOW),
                ),
                "hyperparameter_tuning": TUNE,
            }
        ]
    )
    configuration.to_csv(exp_dir / "run_configuration.csv", index=False)


# ============================================================
# 3. PER-EXPERIMENT TABLE GENERATION
# ============================================================

def _save_experiment_tables(
    results: dict,
    exp_dir: Path,
    exp_label: str,
) -> dict:
    """
    Build and save all tables for one experiment.

    Parameters
    ----------
    results : dict
        Output of ``experiments.run_experiment()``.
    exp_dir : pathlib.Path
        Experiment-specific output directory.
    exp_label : str
        Label added to feature-selection tables, for example
        ``E1_four_class``.

    Returns
    -------
    dict
        In-memory tables needed later for supplementary figures and
        combined E1/E2 outputs.
    """
    tables_dir = exp_dir / "tables"
    _ensure_dirs(tables_dir)

    full_results = results["full"]
    accelerometer_results = _get_accelerometer_results(results)

    table4 = tables.build_table4(full_results)
    table4.to_csv(tables_dir / "table4_long.csv", index=False)
    _pivot_table4_wide(table4).to_csv(
        tables_dir / "table4_wide_f1.csv"
    )

    # Targeted 1-minute Full / No-ACC / ACC-only comparison.
    table5 = tables.build_table5(accelerometer_results)
    table5.to_csv(
        tables_dir / "table5_accelerometer_analysis.csv",
        index=False,
    )

    table6a = tables.build_table6a(full_results, models=PRIMARY_MODELS)
    table6a.to_csv(tables_dir / "table6a_friedman.csv", index=False)

    table6b = tables.build_table6b(full_results, models=PRIMARY_MODELS)
    table6b.to_csv(tables_dir / "table6b_wilcoxon.csv", index=False)

    table7 = tables.build_table7(
        accelerometer_results,
        models=PRIMARY_MODELS,
    )
    table7.to_csv(
        tables_dir / "table7_between_classifier.csv",
        index=False,
    )

    foldwise = tables.build_foldwise_selected_features_table(
        full_results,
        exp_label,
    )
    foldwise.to_csv(
        tables_dir / "foldwise_selected_features.csv",
        index=False,
    )

    one_minute = tables.build_one_minute_consensus_features_table(
        full_results,
        exp_label,
        window=ANALYSIS_WINDOW,
    )
    one_minute.to_csv(
        tables_dir / "one_minute_consensus_features.csv",
        index=False,
    )

    stability = tables.build_within_window_feature_stability_table(
        full_results,
        exp_label,
    )
    stability.to_csv(
        tables_dir / "within_window_feature_stability.csv",
        index=False,
    )

    modality_composition = tables.build_modality_composition_table(
        full_results,
        exp_label,
    )
    modality_composition.to_csv(
        tables_dir / "modality_composition.csv",
        index=False,
    )

    feature_drift = tables.build_feature_drift_table(full_results)
    feature_drift.to_csv(tables_dir / "feature_drift.csv")

    jaccard = tables.jaccard_stability_matrix(full_results)
    jaccard.to_csv(tables_dir / "jaccard_matrix.csv")

    importance_shift = tables.importance_shift_by_modality(full_results)
    importance_shift.to_csv(
        tables_dir / "modality_importance_shift.csv"
    )

    return {
        "table4": table4,
        "table5": table5,
        "table6a": table6a,
        "table6b": table6b,
        "table7": table7,
        "jaccard": jaccard,
        "importance_shift": importance_shift,
    }


# ============================================================
# 4. PER-EXPERIMENT SUPPLEMENTARY FIGURES
# ============================================================

def _save_experiment_figures(
    per_experiment_tables: dict,
    exp_dir: Path,
    exp_label: str,
) -> None:
    """Build and save supplementary figures for one experiment."""
    figures_dir = exp_dir / "figures"
    _ensure_dirs(figures_dir)

    figures.plot_jaccard_heatmap(
        per_experiment_tables["jaccard"],
        title=(
            f"{exp_label}: feature-set overlap across windows\n"
            "(consensus features, >=50% fold frequency)"
        ),
        out_path=figures_dir / "jaccard_heatmap.png",
    )

    figures.plot_modality_importance_shift(
        per_experiment_tables["importance_shift"],
        title=f"{exp_label}: modality importance shift across windows (RF)",
        out_path=figures_dir / "modality_importance_shift.png",
    )

    # The plotting function retains its historical name for compatibility,
    # but the analysis is now the targeted Full / No-ACC / ACC-only study.
    figures.plot_modality_ablation_bars(
        per_experiment_tables["table5"],
        title=(
            f"{exp_label}: accelerometer contribution analysis "
            f"(RF, {ANALYSIS_WINDOW} window)"
        ),
        out_path=figures_dir / "accelerometer_analysis_bars.png",
    )


# ============================================================
# 5. COMBINED-TABLE HELPERS
# ============================================================

def _combine_with_experiment_column(
    df_e1: pd.DataFrame,
    df_e2: pd.DataFrame,
) -> pd.DataFrame:
    """Stack E1 and E2 tables with a leading experiment identifier."""
    e1 = df_e1.copy()
    e1.insert(0, "Exp", "E1")

    e2 = df_e2.copy()
    e2.insert(0, "Exp", "E2")

    return pd.concat([e1, e2], ignore_index=True)


def _combine_table6a(
    table6a_e1: pd.DataFrame,
    table6a_e2: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge E1 and E2 Friedman statistics into one manuscript-style table.

    Output columns are:
    Model, E1_chi_square, E1_p, E2_chi_square, E2_p.
    """
    e1 = table6a_e1.rename(
        columns={
            "chi_square": "E1_chi_square",
            "p_value": "E1_p",
        }
    )
    e2 = table6a_e2.rename(
        columns={
            "chi_square": "E2_chi_square",
            "p_value": "E2_p",
        }
    )
    return e1.merge(e2, on="Model")


# ============================================================
# 6. MAIN EXECUTION
# ============================================================

def main() -> None:
    """Run or reload E1/E2, then generate all tables and figures."""
    e1_dir = RESULTS_DIR / "E1_four_class"
    e2_dir = RESULTS_DIR / "E2_three_class"
    combined_dir = RESULTS_DIR / "combined"

    _ensure_dirs(
        e1_dir,
        e2_dir,
        combined_dir / "tables",
        combined_dir / "figures",
    )

    # ------------------------------------------------------------------
    # Run the computationally expensive nested LOSO pipeline, or reload
    # result objects created by an identical configuration.
    # ------------------------------------------------------------------
    if RERUN_LOSO:
        print("\n" + "=" * 72)
        print("Running E1: four-class classification")
        print(
            f"k={K_FEATURES}, corr_threshold={CORR_THRESHOLD}, "
            f"tune={TUNE}"
        )
        print("=" * 72)

        results_e1 = run_experiment(
            experiment_name="E1_four_class",
            window_files=WINDOW_FILES,
            drop_relaxation=False,
            class_labels=E1_CLASS_LABELS,
            k=K_FEATURES,
            tune=TUNE,
            ablation_window=ANALYSIS_WINDOW,
            corr_threshold=CORR_THRESHOLD,
            validate_features=True,
        )
        joblib.dump(results_e1, e1_dir / "raw_results.joblib")
        _save_run_configuration(results_e1, e1_dir)

        print("\n" + "=" * 72)
        print("Running E2: three-class classification")
        print(
            f"k={K_FEATURES}, corr_threshold={CORR_THRESHOLD}, "
            f"tune={TUNE}"
        )
        print("=" * 72)

        results_e2 = run_experiment(
            experiment_name="E2_three_class",
            window_files=WINDOW_FILES,
            drop_relaxation=True,
            class_labels=E2_CLASS_LABELS,
            k=K_FEATURES,
            tune=TUNE,
            ablation_window=ANALYSIS_WINDOW,
            corr_threshold=CORR_THRESHOLD,
            validate_features=True,
        )
        joblib.dump(results_e2, e2_dir / "raw_results.joblib")
        _save_run_configuration(results_e2, e2_dir)

    else:
        print(
            "Loading existing raw result objects "
            "(RERUN_LOSO=False)."
        )
        results_e1 = joblib.load(e1_dir / "raw_results.joblib")
        results_e2 = joblib.load(e2_dir / "raw_results.joblib")

        # Save an audit summary of the loaded configurations as well.
        _save_run_configuration(results_e1, e1_dir)
        _save_run_configuration(results_e2, e2_dir)

    # ------------------------------------------------------------------
    # Build all per-experiment tables and supplementary figures.
    # ------------------------------------------------------------------
    print("\nBuilding E1 tables and supplementary figures ...")
    e1_tables = _save_experiment_tables(
        results_e1,
        e1_dir,
        "E1_four_class",
    )
    _save_experiment_figures(e1_tables, e1_dir, "E1")

    print("Building E2 tables and supplementary figures ...")
    e2_tables = _save_experiment_tables(
        results_e2,
        e2_dir,
        "E2_three_class",
    )
    _save_experiment_figures(e2_tables, e2_dir, "E2")

    # ------------------------------------------------------------------
    # Build combined E1/E2 tables.
    # ------------------------------------------------------------------
    print("\nBuilding combined E1/E2 tables ...")
    combined_tables_dir = combined_dir / "tables"

    _combine_with_experiment_column(
        e1_tables["table4"],
        e2_tables["table4"],
    ).to_csv(
        combined_tables_dir / "table4_combined.csv",
        index=False,
    )

    _combine_with_experiment_column(
        e1_tables["table5"],
        e2_tables["table5"],
    ).to_csv(
        combined_tables_dir / "table5_combined.csv",
        index=False,
    )

    _combine_table6a(
        e1_tables["table6a"],
        e2_tables["table6a"],
    ).to_csv(
        combined_tables_dir / "table6a_combined.csv",
        index=False,
    )

    _combine_with_experiment_column(
        e1_tables["table7"],
        e2_tables["table7"],
    ).to_csv(
        combined_tables_dir / "table7_combined.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Build the three combined main-text figures.
    # ------------------------------------------------------------------
    print("Building combined main figures ...")
    combined_figures_dir = combined_dir / "figures"

    figures.plot_figure5(
        results_e1["full"],
        results_e2["full"],
        models=PRIMARY_MODELS,
        out_path=combined_figures_dir / "figure5_window_f1.png",
    )

    figures.plot_figure6(
        _get_accelerometer_results(results_e1),
        _get_accelerometer_results(results_e2),
        model="rf",
        out_path=(
            combined_figures_dir / "figure6_subject_heatmap_1min.png"
        ),
    )

    figures.plot_figure7(
        results_e1["full"],
        results_e2["full"],
        window=ANALYSIS_WINDOW,
        models=PRIMARY_MODELS,
        out_path=(
            combined_figures_dir /
            "figure7_confusion_matrices_1min.png"
        ),
    )

    print("\n" + "=" * 72)
    print("ANALYSIS COMPLETE")
    print(f"E1 outputs       -> {e1_dir}/")
    print(f"E2 outputs       -> {e2_dir}/")
    print(f"Combined outputs -> {combined_dir}/")
    print("=" * 72)


if __name__ == "__main__":
    main()
