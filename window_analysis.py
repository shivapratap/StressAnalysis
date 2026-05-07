#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
window_analysis.py
==================
Cross-window temporal analysis for Scientific Reports submission.

Extends model_pipeline4.py with three new experiments:

  E1 — Cross-window statistical comparison
       Friedman test + Nemenyi post-hoc + bootstrap CI across all
       window lengths (1–5 min), per model, under LOSO.

  E2 — ACC ablation
       Full vs No-ACC feature set across all window lengths.
       Determines whether the early-window advantage is genuine
       stress physiology or motion-transient artefact.

  E3 — Feature drift
       Tracks which features are selected at each window length.
       Jaccard stability matrix + importance shift analysis tests
       the SAM→HPA temporal hypothesis.

Output
------
  results/window_comparison_table.csv   — primary results table (Scientific Reports ready)
  results/window_stats_table.csv        — Friedman + Nemenyi + Wilcoxon summary
  results/acc_ablation_table.csv        — ACC ablation with effect sizes
  results/feature_drift_table.csv       — feature frequency shift across windows
  results/figures/                      — all publication figures (300 dpi)

Usage
-----
  python window_analysis.py
  # or from a notebook:
  from window_analysis import run_window_analysis
  results = run_window_analysis(window_csvs, models_of_interest=["logreg", "rf", "svm"])
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
from itertools import combinations, product
from collections import defaultdict

from scipy.stats import wilcoxon, friedmanchisquare
from statsmodels.stats.multitest import multipletests
import scikit_posthocs as sp

# ── import everything from the existing pipeline ──────────────────────────────
from model_pipeline4 import (
    encode_labels,
    run_loso_experiment,
    remove_acc,
    bootstrap_ci,
    bootstrap_diff_ci,
    cohens_d_paired,
    compute_feature_stability,
    format_ci,
    BASE_MODELS,
)

# ── output directories ────────────────────────────────────────────────────────
RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# ── plotting style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.size":        10,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "figure.dpi":       150,
})

WINDOW_LABELS  = ["1 min", "2 min", "3 min", "4 min", "5 min"]
MODEL_COLORS   = {"logreg": "#4C72B0", "rf": "#55A868", "svm": "#C44E52", "xgb": "#8172B2"}
MODEL_DISPLAY  = {"logreg": "LR", "rf": "RF", "svm": "SVM", "xgb": "XGB"}


# ============================================================
# E1 — CROSS-WINDOW STATISTICAL COMPARISON
# ============================================================

def run_window_experiments(window_csvs, k=10, tune=True, feature_filter=None, drop_relaxation=False):
    """
    Run run_loso_experiment for every window CSV and collect results.

    Parameters
    ----------
    window_csvs : dict  {label: path_to_csv}
                  e.g. {"1min": "clean_df_1mins.csv", ...}
    k           : number of features to select per fold
    tune        : whether to run GridSearchCV inside each LOSO fold
    feature_filter : optional callable (e.g. remove_acc)

    Returns
    -------
    window_results : dict  {window_label: run_loso_experiment() tuple}
    """
    window_results = {}
    for label, csv_path in window_csvs.items():
        print(f"\n{'='*55}")
        print(f"  Running LOSO — window: {label}  |  file: {csv_path}")
        print(f"{'='*55}")
        df = pd.read_csv(csv_path)
        
        if drop_relaxation:
            df = df[df["Stress Stage"] != 1]
            print("Dropping Relaxation Phase")
        
        
        # df = subject_wise_normalization(df)
        
        window_results[label] = run_loso_experiment(
            df, k=k, tune=tune, feature_filter=feature_filter
        )
    return window_results


def build_cross_window_ci_table(window_results, metric="f1"):
    """
    Primary results table: mean ± 95% CI for every (window, model) combination.
    This is Table 1 of the Scientific Reports paper.
    """
    rows = []
    for win_label, result in window_results.items():
        summary_df = result[0]
        fold_scores = result[3]
        for _, row in summary_df.iterrows():
            model = row["model"]
            # Re-derive CI directly from fold scores for transparency
            scores = np.array(fold_scores[model][metric])
            mean, lo, hi = bootstrap_ci(scores)
            rows.append({
                "Window":      win_label,
                "Model":       MODEL_DISPLAY.get(model, model.upper()),
                "model_key":   model,
                f"{metric}_mean": mean,
                f"{metric}_CI_lo": lo,
                f"{metric}_CI_hi": hi,
                f"{metric}_formatted": format_ci(mean, (lo, hi)),
                "n_folds":     len(scores),
            })
    return pd.DataFrame(rows)


def friedman_across_windows(window_results, model="rf", metric="f1"):
    """
    Friedman test treating windows as conditions, subjects as blocks.

    For each subject (LOSO fold), we have one score per window condition.
    This is the correct paired non-parametric test for the window comparison.

    Returns stat, p-value, and the score matrix (subjects × windows).
    """
    window_labels = list(window_results.keys())
    # Collect per-fold (per-subject) scores for the chosen model
    fold_score_lists = [
        window_results[w][3][model][metric]   # list of N_subject scores
        for w in window_labels
    ]

    # Verify all windows have the same number of folds
    lengths = [len(s) for s in fold_score_lists]
    if len(set(lengths)) > 1:
        raise ValueError(
            f"Unequal fold counts across windows: {dict(zip(window_labels, lengths))}. "
            "Ensure all CSVs have the same subjects."
        )

    stat, p = friedmanchisquare(*fold_score_lists)
    score_matrix = pd.DataFrame(
        np.array(fold_score_lists).T,
        columns=window_labels
    )
    return stat, p, score_matrix


def nemenyi_across_windows(score_matrix):
    """Nemenyi post-hoc test on the window × subject score matrix."""
    return sp.posthoc_nemenyi_friedman(score_matrix)


def wilcoxon_window_pairs(window_results, model="rf", metric="f1",
                          reference_window=None):
    """
    All pairwise (or reference-vs-rest) Wilcoxon signed-rank tests
    across window conditions with Holm-Bonferroni correction.

    Parameters
    ----------
    reference_window : str or None
        If given, compare all windows to this reference only.
        If None, run all C(n_windows, 2) pairs.
    """
    window_labels = list(window_results.keys())
    scores = {
        w: np.array(window_results[w][3][model][metric])
        for w in window_labels
    }

    if reference_window:
        pairs = [(reference_window, w) for w in window_labels if w != reference_window]
    else:
        pairs = list(combinations(window_labels, 2))

    rows = []
    for a, b in pairs:
        stat, p = wilcoxon(scores[a], scores[b])
        d = cohens_d_paired(scores[a], scores[b])
        ci_lo, ci_hi = bootstrap_diff_ci(scores[a], scores[b])
        rows.append({
            "comparison":       f"{a} vs {b}",
            "window_a":         a,
            "window_b":         b,
            "mean_a":           scores[a].mean(),
            "mean_b":           scores[b].mean(),
            "mean_diff":        scores[a].mean() - scores[b].mean(),
            "CI_diff_lo":       ci_lo,
            "CI_diff_hi":       ci_hi,
            "wilcoxon_stat":    stat,
            "p_value":          p,
            "cohens_d":         d,
        })

    df = pd.DataFrame(rows)
    reject, p_adj, _, _ = multipletests(df["p_value"], method="holm")
    df["p_adj"]        = p_adj
    df["significant"]  = reject
    return df


def build_stats_summary(window_results, models_of_interest=None, metric="f1"):
    """
    Full statistical summary table for all models of interest:
    Friedman stat/p, then pairwise Wilcoxon (vs 5-min reference).
    """
    if models_of_interest is None:
        models_of_interest = list(BASE_MODELS.keys())

    summary_rows = []
    nemenyi_results = {}

    for model in models_of_interest:
        stat, p, score_matrix = friedman_across_windows(window_results, model, metric)
        nemenyi_results[model] = nemenyi_across_windows(score_matrix)

        pairwise = wilcoxon_window_pairs(
            window_results, model, metric,
            reference_window=list(window_results.keys())[-1]  # 5-min as reference
        )

        for _, row in pairwise.iterrows():
            summary_rows.append({
                "Model":            MODEL_DISPLAY.get(model, model.upper()),
                "Friedman_stat":    round(stat, 4),
                "Friedman_p":       round(p, 4),
                "Comparison":       row["comparison"],
                "Mean_A":           round(row["mean_a"], 3),
                "Mean_B":           round(row["mean_b"], 3),
                "Mean_diff":        round(row["mean_diff"], 3),
                "CI_diff":          f"[{row['CI_diff_lo']:.3f}, {row['CI_diff_hi']:.3f}]",
                "Cohen_d":          round(row["cohens_d"], 3),
                "p_adj (Holm)":     round(row["p_adj"], 4),
                "Significant":      row["significant"],
            })

    return pd.DataFrame(summary_rows), nemenyi_results


# ============================================================
# E2 — ACC ABLATION ACROSS WINDOWS
# ============================================================

def run_acc_ablation(window_csvs, k=10, tune=True, drop_relaxation=False):
    """
    Run Full and No-ACC experiments for every window length.

    Returns two result dicts: full_results, noACC_results
    (both keyed by window label).
    """
    print("\n" + "="*55)
    print("  E2 — ACC ABLATION  (Full feature set)")
    print("="*55)
    full_results = run_window_experiments(window_csvs, k=k, tune=tune)

    print("\n" + "="*55)
    print("  E2 — ACC ABLATION  (No accelerometer)")
    print("="*55)
    noACC_results = run_window_experiments(
        window_csvs, k=k, tune=tune, feature_filter=remove_acc, drop_relaxation=drop_relaxation
    )

    return full_results, noACC_results


def build_acc_ablation_table(full_results, noACC_results,
                              models_of_interest=None, metric="f1"):
    """
    Compare Full vs No-ACC across all window lengths per model.
    Includes Wilcoxon + Cohen's d + bootstrap CI on the difference.
    This directly tests whether the early-window advantage survives
    accelerometer removal.
    """
    if models_of_interest is None:
        models_of_interest = list(BASE_MODELS.keys())

    rows = []
    for win_label in full_results:
        for model in models_of_interest:
            full_f1  = np.array(full_results[win_label][3][model][metric])
            noACC_f1 = np.array(noACC_results[win_label][3][model][metric])

            stat, p = wilcoxon(full_f1, noACC_f1)
            d = cohens_d_paired(full_f1, noACC_f1)
            ci_lo, ci_hi = bootstrap_diff_ci(full_f1, noACC_f1)

            rows.append({
                "Window":        win_label,
                "Model":         MODEL_DISPLAY.get(model, model.upper()),
                "model_key":     model,
                "Full_F1":       round(full_f1.mean(), 3),
                "NoACC_F1":      round(noACC_f1.mean(), 3),
                "Delta_F1":      round(full_f1.mean() - noACC_f1.mean(), 3),
                "CI_delta":      f"[{ci_lo:.3f}, {ci_hi:.3f}]",
                "Cohen_d":       round(d, 3),
                "p_value":       round(p, 4),
            })

    df = pd.DataFrame(rows)
    # Holm correction within each model
    for model in models_of_interest:
        mask = df["model_key"] == model
        if mask.sum() > 1:
            reject, p_adj, _, _ = multipletests(df.loc[mask, "p_value"], method="holm")
            df.loc[mask, "p_adj"]       = p_adj
            df.loc[mask, "significant"] = reject
        else:
            df.loc[mask, "p_adj"]       = df.loc[mask, "p_value"]
            df.loc[mask, "significant"] = False

    return df.drop(columns="model_key")


# ============================================================
# E3 — FEATURE DRIFT ACROSS WINDOWS
# ============================================================

def build_feature_drift_table(window_results):
    """
    Collect feature selection frequency for each window length.
    Returns a wide DataFrame: rows = features, columns = window labels.
    A high-frequency feature in early windows but not later ones
    indicates SAM-axis dominance in the early window.
    """
    all_freqs = {}
    for win_label, result in window_results.items():
        feature_df = result[1]   # (feature, frequency) DataFrame
        all_freqs[win_label] = feature_df.set_index("feature")["frequency"]

    drift_df = pd.DataFrame(all_freqs).fillna(0.0)

    # Add a "drift score": max frequency range across windows.
    # High drift = feature is window-dependent (interesting).
    drift_df["drift_range"] = drift_df.max(axis=1) - drift_df.min(axis=1)
    drift_df["peak_window"] = drift_df[list(window_results.keys())].idxmax(axis=1)

    return drift_df.sort_values("drift_range", ascending=False)


def jaccard_stability_matrix(window_results, threshold=0.5):
    """
    Compute Jaccard similarity between the consensus feature sets
    of every pair of window lengths.

    A high off-diagonal value means those two windows agree on features.
    """
    window_labels = list(window_results.keys())
    consensus_sets = {}
    for w in window_labels:
        feat_df = window_results[w][1]
        consensus_sets[w] = set(
            feat_df.loc[feat_df["frequency"] >= threshold, "feature"]
        )

    n = len(window_labels)
    matrix = np.zeros((n, n))
    for i, j in product(range(n), range(n)):
        a = consensus_sets[window_labels[i]]
        b = consensus_sets[window_labels[j]]
        matrix[i, j] = len(a & b) / len(a | b) if (a | b) else 0.0

    return pd.DataFrame(matrix, index=window_labels, columns=window_labels)


def importance_shift_by_modality(window_results, modality_map):
    """
    Aggregate feature importance by signal modality at each window length.

    Parameters
    ----------
    modality_map : dict  {feature_name_substring: modality_label}
                   e.g. {"HR": "HR", "EDA": "EDA", "Acc": "ACC",
                          "Temp": "Temp", "SpO2": "SpO2"}

    Returns a DataFrame: rows = window labels, columns = modalities,
    values = mean importance across all features in that modality.

    This is the key test of the SAM/HPA temporal hypothesis:
    we expect EDA + HR (SAM-driven) to dominate early windows,
    and entropy/frequency features to grow at later windows.
    """
    rows = []
    for win_label, result in window_results.items():
        imp_df = result[2]   # (feature, importance_mean, importance_std)
        row = {"window": win_label}
        for substring, modality in modality_map.items():
            mask = imp_df["feature"].str.contains(substring, case=False)
            row[modality] = imp_df.loc[mask, "importance_mean"].mean()
        rows.append(row)

    return pd.DataFrame(rows).set_index("window")


# ============================================================
# FIGURES
# ============================================================

def plot_window_f1_ci(ci_table, metric="f1", models_of_interest=None):
    """
    Figure 1 (Scientific Reports): macro-F1 with 95% bootstrap CI
    for each model across window lengths. One line per model,
    shaded CI band. Clear visual of the early-window effect.
    """
    if models_of_interest is None:
        models_of_interest = list(MODEL_COLORS.keys())

    windows = ci_table["Window"].unique()
    x = np.arange(len(windows))

    fig, ax = plt.subplots(figsize=(8, 4.5))

    for model_key in models_of_interest:
        display = MODEL_DISPLAY.get(model_key, model_key.upper())
        sub = (ci_table[ci_table["model_key"] == model_key]
               .set_index("Window")
               .reindex(windows))
        means = sub[f"{metric}_mean"].values
        lo    = sub[f"{metric}_CI_lo"].values
        hi    = sub[f"{metric}_CI_hi"].values
        color = MODEL_COLORS.get(model_key, "gray")

        ax.plot(x, means, marker="o", label=display, color=color, linewidth=1.8, markersize=5)
        ax.fill_between(x, lo, hi, alpha=0.15, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(windows)
    ax.set_xlabel("Analysis window length")
    ax.set_ylabel("Macro F1 (LOSO, 95% CI)")
    ax.set_title("Classification performance across temporal windows — LOSO CV")
    ax.legend(framealpha=0.9, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))

    plt.tight_layout()
    out = FIGURES_DIR / "fig1_window_f1_ci.png"
    plt.savefig(out, dpi=300)
    plt.show()
    print(f"Saved → {out}")


def plot_acc_ablation(ablation_table, models_of_interest=None):
    """
    Figure 2: Grouped bar chart showing Full vs No-ACC F1
    for each window length, faceted by model.
    The critical plot for the ACC confound argument.
    """
    if models_of_interest is None:
        models_of_interest = list(MODEL_DISPLAY.values())

    models_of_interest_display = [MODEL_DISPLAY.get(m, m.upper())
                                   for m in models_of_interest
                                   if MODEL_DISPLAY.get(m, m.upper()) in
                                   ablation_table["Model"].unique()]
    # Fallback: use whatever is in the table
    if not models_of_interest_display:
        models_of_interest_display = ablation_table["Model"].unique().tolist()

    n_models = len(models_of_interest_display)
    fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4.5), sharey=True)
    if n_models == 1:
        axes = [axes]

    windows = ablation_table["Window"].unique()
    x = np.arange(len(windows))
    width = 0.35

    for ax, model_display in zip(axes, models_of_interest_display):
        sub = ablation_table[ablation_table["Model"] == model_display]
        sub = sub.set_index("Window").reindex(windows)

        bars_full  = ax.bar(x - width/2, sub["Full_F1"],  width,
                            label="Full", color="#4C72B0", alpha=0.85)
        bars_noACC = ax.bar(x + width/2, sub["NoACC_F1"], width,
                            label="No ACC", color="#DD8452", alpha=0.85)

        # Significance markers
        for i, win in enumerate(windows):
            row = sub.loc[win] if win in sub.index else None
            if row is not None and not pd.isna(row.get("significant", np.nan)):
                if row["significant"]:
                    y_top = max(row["Full_F1"], row["NoACC_F1"]) + 0.02
                    ax.text(i, y_top, "*", ha="center", va="bottom", fontsize=12)

        ax.set_title(model_display)
        ax.set_xticks(x)
        ax.set_xticklabels(windows, rotation=30, ha="right")
        ax.set_ylim(0, 1.1)
        if ax == axes[0]:
            ax.set_ylabel("Macro F1 (LOSO)")
            ax.legend(fontsize=8)

    fig.suptitle("ACC ablation: full vs no-accelerometer feature set — LOSO CV", y=1.02)
    plt.tight_layout()
    out = FIGURES_DIR / "fig2_acc_ablation.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved → {out}")


def plot_jaccard_heatmap(jaccard_df):
    """
    Figure 3a: Jaccard similarity matrix across window lengths.
    Off-diagonal values show how much the consensus feature sets
    agree between window conditions.
    """
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    mask = np.eye(len(jaccard_df), dtype=bool)   # mask diagonal (trivially 1.0)
    sns.heatmap(
        jaccard_df, annot=True, fmt=".2f", cmap="Blues",
        vmin=0, vmax=1, mask=mask, ax=ax,
        linewidths=0.5, linecolor="white",
        cbar_kws={"label": "Jaccard similarity"}
    )
    ax.set_title("Feature set overlap between window conditions\n(consensus features, ≥50% fold frequency)")
    ax.set_xlabel("Window length")
    ax.set_ylabel("Window length")
    plt.tight_layout()
    out = FIGURES_DIR / "fig3a_jaccard_heatmap.png"
    plt.savefig(out, dpi=300)
    plt.show()
    print(f"Saved → {out}")


def plot_modality_importance_shift(importance_shift_df):
    """
    Figure 3b: Stacked area chart of feature importance by modality
    across window lengths. Tests the SAM (EDA/HR dominate early)
    vs HPA (entropy/frequency grow later) temporal hypothesis.
    """
    modalities = importance_shift_df.columns.tolist()
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#937860", "#DA8BC3"]

    fig, ax = plt.subplots(figsize=(7, 4))
    windows = importance_shift_df.index.tolist()
    x = np.arange(len(windows))

    # Normalise rows so stacks sum to 1
    normed = importance_shift_df.div(importance_shift_df.sum(axis=1), axis=0)

    bottom = np.zeros(len(windows))
    for i, (mod, color) in enumerate(zip(modalities, colors)):
        vals = normed[mod].values
        ax.bar(x, vals, bottom=bottom, label=mod, color=color, alpha=0.85, width=0.55)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(windows)
    ax.set_xlabel("Analysis window length")
    ax.set_ylabel("Normalised feature importance share")
    ax.set_title("Modality importance shift across window lengths (RF)")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    out = FIGURES_DIR / "fig3b_modality_shift.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved → {out}")


def plot_nemenyi_heatmap(nemenyi_results, alpha=0.05):
    """
    Supplementary figure: Nemenyi p-value heatmaps for each model,
    annotated to show which window pairs differ significantly.
    """
    n_models = len(nemenyi_results)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.5))
    if n_models == 1:
        axes = [axes]

    for ax, (model_key, nem_df) in zip(axes, nemenyi_results.items()):
        display = MODEL_DISPLAY.get(model_key, model_key.upper())
        # Mask upper triangle for readability
        mask = np.triu(np.ones_like(nem_df, dtype=bool), k=1)
        annot = nem_df.applymap(lambda v: f"{v:.3f}")
        sns.heatmap(
            nem_df, annot=annot, fmt="s", cmap="RdYlGn_r",
            vmin=0, vmax=0.1, ax=ax, mask=mask,
            linewidths=0.5, linecolor="white",
            cbar_kws={"label": "p-value"}
        )
        ax.set_title(f"{display} — Nemenyi post-hoc")

    fig.suptitle(f"Nemenyi post-hoc p-values across window lengths (α = {alpha})", y=1.02)
    plt.tight_layout()
    out = FIGURES_DIR / "supp_nemenyi_heatmaps.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved → {out}")


def plot_delta_f1_vs_5min(ci_table, metric="f1", models_of_interest=None):
    """
    Supplementary figure: ΔF1 relative to 5-min baseline for each window/model.
    Positive = early window outperforms full epoch.
    Error bars = propagated bootstrap CI.
    """
    if models_of_interest is None:
        models_of_interest = list(MODEL_COLORS.keys())

    reference = list(ci_table["Window"].unique())[-1]
    windows_no_ref = [w for w in ci_table["Window"].unique() if w != reference]
    x = np.arange(len(windows_no_ref))
    width = 0.8 / len(models_of_interest)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")

    for i, model_key in enumerate(models_of_interest):
        display = MODEL_DISPLAY.get(model_key, model_key.upper())
        color   = MODEL_COLORS.get(model_key, "gray")
        sub     = ci_table[ci_table["model_key"] == model_key].set_index("Window")
        ref_mean = sub.loc[reference, f"{metric}_mean"]

        deltas = []
        err_lo, err_hi = [], []
        for w in windows_no_ref:
            if w in sub.index:
                m   = sub.loc[w, f"{metric}_mean"]
                lo  = sub.loc[w, f"{metric}_CI_lo"]
                hi  = sub.loc[w, f"{metric}_CI_hi"]
                deltas.append(m - ref_mean)
                err_lo.append(m - lo)
                err_hi.append(hi - m)
            else:
                deltas.append(np.nan)
                err_lo.append(0)
                err_hi.append(0)

        offset = (i - len(models_of_interest) / 2 + 0.5) * width
        ax.bar(x + offset, deltas, width, label=display, color=color, alpha=0.82,
               yerr=[err_lo, err_hi], capsize=3, error_kw={"linewidth": 0.8})

    ax.set_xticks(x)
    ax.set_xticklabels(windows_no_ref)
    ax.set_xlabel("Analysis window")
    ax.set_ylabel(f"ΔMacro F1 vs {reference} baseline")
    ax.set_title(f"Early-window performance gain relative to full {reference} epoch")
    ax.legend(fontsize=9)
    plt.tight_layout()
    out = FIGURES_DIR / "supp_delta_f1_vs_5min.png"
    plt.savefig(out, dpi=300)
    plt.show()
    print(f"Saved → {out}")


# ============================================================
# OUTPUT: Scientific Reports tables
# ============================================================

def print_sci_reports_table(ci_table, metric="f1"):
    """
    Print and save the primary results table in a format
    ready for copy-paste into the manuscript.
    Pivot: rows = models, columns = window lengths.
    """
    pivot = ci_table.pivot(
        index="Model",
        columns="Window",
        values=f"{metric}_formatted"
    )
    print("\n" + "="*70)
    print("TABLE 1 — Macro F1 (mean, 95% CI) across window lengths — LOSO CV")
    print("="*70)
    print(pivot.to_string())
    print("\n--- LaTeX ---")
    print(pivot.to_latex())

    out = RESULTS_DIR / "window_comparison_table.csv"
    pivot.to_csv(out)
    print(f"\nSaved → {out}")
    return pivot


def save_all_tables(ci_table, stats_df, ablation_df, drift_df):
    """Save all result tables to results/."""
    ci_table.drop(columns=["model_key"], errors="ignore").to_csv(
        RESULTS_DIR / "window_ci_raw.csv", index=False
    )
    stats_df.to_csv(RESULTS_DIR / "window_stats_table.csv", index=False)
    ablation_df.to_csv(RESULTS_DIR / "acc_ablation_table.csv", index=False)
    drift_df.to_csv(RESULTS_DIR / "feature_drift_table.csv")
    print(f"\nAll tables saved to {RESULTS_DIR}/")


# ============================================================
# MAIN ORCHESTRATOR
# ============================================================

def run_window_analysis(
    window_csvs,
    models_of_interest=None,
    k=0.06,
    tune=True,
    run_ablation=True,
    drop_relaxation=False,
    modality_map=None,
    metric="f1",
):
    """
    Full analysis pipeline for the Scientific Reports window study.

    Parameters
    ----------
    window_csvs : dict  {label: csv_path}
        e.g. {"1min": "clean_df_1mins.csv", ...}

    models_of_interest : list of model keys, default all four
    k                  : float (0,1) for proportional selection (recommended)
                         or int for absolute feature count.
                         Default 0.08 = top 8% of each condition's feature pool.
                         Use proportional k whenever comparing experiments with
                         different feature pools (Full vs No_Acc vs HR_EDA) to
                         ensure each condition is equally selective.
    tune               : run GridSearchCV inside each LOSO fold
    run_ablation       : run E2 ACC ablation (doubles compute time)
    modality_map       : dict for E3 modality grouping
    metric             : "f1" (macro) or "acc"
    """
    if models_of_interest is None:
        models_of_interest = list(BASE_MODELS.keys())

    if modality_map is None:
        # Default to PhysioNet Non-EEG dataset signal modalities
        modality_map = {
            "HR":   "HR",
            "EDA":  "EDA",
            "Acc":  "ACC",
            "Temp": "Temp",
            "SpO2": "SpO2",
        }

    # ── E1: Run LOSO for each window length ──────────────────────────────────
    print("\n" + "#"*55)
    print("  E1 — CROSS-WINDOW LOSO EXPERIMENTS")
    print("#"*55)
    window_results = run_window_experiments(window_csvs, k=k, tune=tune, drop_relaxation=drop_relaxation)

    ci_table = build_cross_window_ci_table(window_results, metric=metric)
    print_sci_reports_table(ci_table, metric=metric)

    stats_df, nemenyi_results = build_stats_summary(
        window_results, models_of_interest=models_of_interest, metric=metric
    )
    print("\n" + "="*70)
    print("STATISTICAL COMPARISON — Friedman + Wilcoxon (vs 5-min, Holm-corrected)")
    print("="*70)
    print(stats_df.to_string(index=False))
    stats_df.to_csv(RESULTS_DIR / "window_stats_table.csv", index=False)

    # ── E2: ACC ablation ─────────────────────────────────────────────────────
    ablation_df = pd.DataFrame()
    if run_ablation:
        print("\n" + "#"*55)
        print("  E2 — ACC ABLATION")
        print("#"*55)
        full_results, noACC_results = run_acc_ablation(window_csvs, k=k, tune=tune, drop_relaxation=drop_relaxation)
        ablation_df = build_acc_ablation_table(
            full_results, noACC_results,
            models_of_interest=models_of_interest, metric=metric
        )
        print("\n" + "="*70)
        print("ACC ABLATION TABLE")
        print("="*70)
        print(ablation_df.to_string(index=False))
        ablation_df.to_csv(RESULTS_DIR / "acc_ablation_table.csv", index=False)
    else:
        full_results = window_results

    # ── E3: Feature drift ────────────────────────────────────────────────────
    print("\n" + "#"*55)
    print("  E3 — FEATURE DRIFT ANALYSIS")
    print("#"*55)
    drift_df    = build_feature_drift_table(window_results)
    jaccard_df  = jaccard_stability_matrix(window_results)

    print("\nTop 15 features by drift range (most window-dependent):")
    print(drift_df.head(15)[list(window_csvs.keys()) + ["drift_range", "peak_window"]].to_string())
    print("\nJaccard similarity matrix across window conditions:")
    print(jaccard_df.round(3).to_string())

    drift_df.to_csv(RESULTS_DIR / "feature_drift_table.csv")
    jaccard_df.to_csv(RESULTS_DIR / "jaccard_matrix.csv")

    imp_shift_df = importance_shift_by_modality(window_results, modality_map)
    print("\nModality importance shift:")
    print(imp_shift_df.round(4).to_string())
    imp_shift_df.to_csv(RESULTS_DIR / "modality_importance_shift.csv")

    # ── Figures ───────────────────────────────────────────────────────────────
    print("\n" + "#"*55)
    print("  GENERATING FIGURES")
    print("#"*55)
    plot_window_f1_ci(ci_table, metric=metric, models_of_interest=models_of_interest)
    plot_delta_f1_vs_5min(ci_table, metric=metric, models_of_interest=models_of_interest)
    plot_jaccard_heatmap(jaccard_df)
    plot_modality_importance_shift(imp_shift_df)
    plot_nemenyi_heatmap(nemenyi_results)
    if run_ablation and not ablation_df.empty:
        plot_acc_ablation(ablation_df, models_of_interest=models_of_interest)

    print("\n" + "="*55)
    print("  ANALYSIS COMPLETE")
    print(f"  Tables  → {RESULTS_DIR}/")
    print(f"  Figures → {FIGURES_DIR}/")
    print("="*55)

    return {
        "window_results":  window_results,
        "ci_table":        ci_table,
        "stats_df":        stats_df,
        "nemenyi_results": nemenyi_results,
        "ablation_df":     ablation_df,
        "drift_df":        drift_df,
        "jaccard_df":      jaccard_df,
        "imp_shift_df":    imp_shift_df,
    }


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    # ── Configure your CSV paths here ────────────────────────────────────────
    WINDOW_CSVS = {
        "30secs" : "clean_df_30secs.csv",
        "1min": "clean_df_1mins.csv",
        "2min": "clean_df_2mins.csv",
        "3min": "clean_df_3mins.csv",
        "4min": "clean_df_4mins.csv",
        "5min": "clean_df_5mins.csv"
    }

    results = run_window_analysis(
        window_csvs        = WINDOW_CSVS,
        models_of_interest = ["logreg", "rf", "svm", "xgb"],  # drop XGB if slow
        #models_of_interest = ["logreg", "rf"],
        k                  = 10,   # proportional: top 8% of each condition's pool
        tune               = True,
        run_ablation       = True,
        drop_relaxation    = True,
        metric             = "f1",
    )
