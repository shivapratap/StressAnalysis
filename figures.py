#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figures.py
===========

Builds the figures needed for the Results section from the dicts
returned by `experiments.run_experiment()` for E1 and E2.

  Figure 5 -- plot_figure5()
              Macro-F1 curves with 95% bootstrap CI for LR/RF/SVM/XGB
              across the six temporal windows, E1 (left panel) and E2
              (right panel), with a dashed vertical line at the
              1-minute window and a dotted Dummy-baseline reference
              line.

  Figure 6 -- plot_figure6()
              Subject-wise macro-F1 heatmap for RF at the 1-minute
              window, E1 (left) and E2 (right).

  Figure 7 -- plot_figure7()
              Normalised LOSO-aggregated confusion matrices at the
              1-minute window: E1 (top row) and E2 (bottom row),
              columns = LR/RF/SVM/XGB.

  Supplementary:
    plot_jaccard_heatmap()            -- Figure-3a-style window x window
                                          Jaccard similarity matrix.
    plot_modality_importance_shift()  -- stacked-area modality
                                          importance share across
                                          windows.
    plot_modality_ablation_bars()     -- Table 5 as a bar chart
                                          (Full vs each No-X condition).

Every plotting function takes an explicit `out_path` (pathlib.Path or
str). If `out_path` is given, the figure is saved at 300 dpi and the
figure is closed (not shown) -- this keeps batch runs from popping up
dozens of interactive windows. If `out_path` is None, the figure is
left open (useful in notebooks).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from core_pipeline import LOSOResult, MODEL_DISPLAY, PRIMARY_MODELS, sorted_subjects
from experiments import WINDOW_ORDER

MODEL_COLORS = {"logreg": "#4C72B0", "rf": "#55A868", "svm": "#C44E52", "xgb": "#8172B2"}


def _save_or_show(fig, out_path):
    if out_path is not None:
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved -> {out_path}")
    else:
        plt.show()


def _window_order(full_results: Dict[str, LOSOResult]) -> List[str]:
    return [w for w in WINDOW_ORDER if w in full_results]


# ============================================================
# FIGURE 5 -- MACRO-F1 CURVES ACROSS WINDOWS (E1 left, E2 right)
# ============================================================

def _plot_f1_curves_on_axis(ax, full_results: Dict[str, LOSOResult],
                             models: List[str], title: str):
    """Draw one panel of Figure 5 (used for both E1 and E2)."""
    windows = _window_order(full_results)
    x = np.arange(len(windows))

    for model in models:
        color = MODEL_COLORS.get(model, "gray")
        means, los, his = [], [], []
        for w in windows:
            row = full_results[w].summary_df.set_index("model").loc[model]
            means.append(row["f1_mean"])
            los.append(row["f1_ci"][0])
            his.append(row["f1_ci"][1])
        ax.plot(x, means, marker="o", label=MODEL_DISPLAY.get(model, model.upper()),
                color=color, linewidth=1.8, markersize=5)
        ax.fill_between(x, los, his, alpha=0.15, color=color)

    # Dummy baseline (dotted horizontal line at the Dummy F1, averaged
    # across windows -- the Dummy score should be essentially constant).
    if "dummy" in full_results[windows[0]].summary_df["model"].values:
        dummy_f1 = np.mean([
            full_results[w].summary_df.set_index("model").loc["dummy", "f1_mean"]
            for w in windows
        ])
        ax.axhline(dummy_f1, color="gray", linestyle=":", linewidth=1.2,
                   label=f"Dummy baseline (F1={dummy_f1:.2f})")

    # Dashed vertical line at the 1-minute window.
    if "1min" in windows:
        ax.axvline(windows.index("1min"), color="black", linestyle="--",
                   linewidth=1.0, alpha=0.6)
        ax.text(windows.index("1min"), ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else 0.02,
                "1-min\noptimum", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(windows)
    ax.set_xlabel("Analysis window length")
    ax.set_ylabel("Macro F1 (LOSO)")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    ax.legend(fontsize=8, framealpha=0.9)


def plot_figure5(
    e1_full: Dict[str, LOSOResult],
    e2_full: Dict[str, LOSOResult],
    models: Optional[List[str]] = None,
    e1_title: str = "(a) E1 - 4-class\n(Relaxation . Physical . Cognitive . Emotional)",
    e2_title: str = "(b) E2 - 3-class\n(Physical . Cognitive . Emotional)",
    out_path=None,
):
    """
    Figure 5: macro-F1 curves with 95% bootstrap CI across the six
    temporal windows, for E1 (left) and E2 (right).
    """
    if models is None:
        models = PRIMARY_MODELS

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    _plot_f1_curves_on_axis(axes[0], e1_full, models, e1_title)
    _plot_f1_curves_on_axis(axes[1], e2_full, models, e2_title)
    axes[1].set_ylabel("")

    fig.suptitle("Macro-F1 across temporal windows (LOSO, 95% bootstrap CI)")
    fig.tight_layout()
    _save_or_show(fig, out_path)
    return fig


# ============================================================
# FIGURE 6 -- SUBJECT-WISE F1 HEATMAP, RF, 1-MIN (E1 left, E2 right)
# ============================================================

def plot_figure6(
    e1_ablation: Dict[str, LOSOResult],
    e2_ablation: Dict[str, LOSOResult],
    model: str = "rf",
    window_label: str = "1-minute window",
    out_path=None,
):
    """
    Figure 6: subject-wise macro-F1 heatmap for `model` (default RF) at
    the 1-minute window, E1 (left) and E2 (right).

    Uses `ablation_results["Full"]` from each experiment, which contains
    the 1-minute-window LOSOResult with per-subject scores.
    """
    e1_scores = e1_ablation["Full"].subject_scores[model]
    e2_scores = e2_ablation["Full"].subject_scores[model]

    subjects = sorted_subjects(set(e1_scores) | set(e2_scores))

    e1_col = [e1_scores.get(s, {}).get("f1", np.nan) for s in subjects]
    e2_col = [e2_scores.get(s, {}).get("f1", np.nan) for s in subjects]

    heat_df = pd.DataFrame(
        {"E1 (4-class)": e1_col, "E2 (3-class)": e2_col},
        index=[str(s) for s in subjects],
    )

    fig, ax = plt.subplots(figsize=(5, 0.35 * len(subjects) + 1.5))
    sns.heatmap(
        heat_df, annot=True, fmt=".2f", cmap="RdYlGn",
        vmin=0, vmax=1, linewidths=0.5, linecolor="white",
        cbar_kws={"label": "Macro F1"}, ax=ax,
    )
    ax.set_title(f"Subject-wise macro-F1 ({MODEL_DISPLAY.get(model, model.upper())}, "
                  f"{window_label})")
    ax.set_xlabel("")
    ax.set_ylabel("LOSO test subject")
    fig.tight_layout()
    _save_or_show(fig, out_path)
    return fig


# ============================================================
# FIGURE 7 -- CONFUSION MATRICES AT 1-MIN (E1 top row, E2 bottom row)
# ============================================================

def _plot_confusion_row(axes_row, result: LOSOResult, models: List[str], row_label: str):
    for ax, model in zip(axes_row, models):
        y_true = result.all_preds[model]["y_true"]
        y_pred = result.all_preds[model]["y_pred"]
        cm = confusion_matrix(y_true, y_pred, normalize="true")
        labels = result.class_labels

        sns.heatmap(
            cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
            xticklabels=labels, yticklabels=labels, ax=ax, cbar=False,
        )
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, va="center")
        ax.set_title(f"{MODEL_DISPLAY.get(model, model.upper())}\nF1={result.summary_df.set_index('model').loc[model, 'f1_mean']:.3f}",
                      fontsize=9)
        ax.set_xlabel("Predicted")
        if ax is axes_row[0]:
            ax.set_ylabel(f"{row_label}\nTrue")
        else:
            ax.set_ylabel("")


def plot_figure7(
    e1_full: Dict[str, LOSOResult],
    e2_full: Dict[str, LOSOResult],
    window: str = "1min",
    models: Optional[List[str]] = None,
    out_path=None,
):
    """
    Figure 7: normalised LOSO-aggregated confusion matrices at `window`
    (default 1-minute), E1 (top row) and E2 (bottom row), columns =
    `models` (default LR/RF/SVM/XGB).
    """
    if models is None:
        models = PRIMARY_MODELS

    fig, axes = plt.subplots(2, len(models), figsize=(3.2 * len(models), 6.4))
    _plot_confusion_row(axes[0], e1_full[window], models, "E1")
    _plot_confusion_row(axes[1], e2_full[window], models, "E2")

    fig.suptitle(f"Normalised LOSO-aggregated confusion matrices ({window} window)")
    fig.tight_layout()
    _save_or_show(fig, out_path)
    return fig


# ============================================================
# SUPPLEMENTARY FIGURES
# ============================================================

def plot_jaccard_heatmap(jaccard_df: pd.DataFrame, title: str, out_path=None):
    """Window x window Jaccard similarity heatmap of consensus features."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    mask = np.eye(len(jaccard_df), dtype=bool)
    sns.heatmap(
        jaccard_df, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
        mask=mask, linewidths=0.5, linecolor="white",
        cbar_kws={"label": "Jaccard similarity"}, ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Window length")
    ax.set_ylabel("Window length")
    fig.tight_layout()
    _save_or_show(fig, out_path)
    return fig


def plot_modality_importance_shift(imp_shift_df: pd.DataFrame, title: str, out_path=None):
    """Stacked bar chart of normalised modality importance share across windows."""
    normed = imp_shift_df.div(imp_shift_df.sum(axis=1), axis=0).fillna(0.0)
    windows = normed.index.tolist()
    x = np.arange(len(windows))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#937860"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(windows))
    for color, modality in zip(colors, normed.columns):
        vals = normed[modality].values
        ax.bar(x, vals, bottom=bottom, label=modality, color=color, alpha=0.85, width=0.55)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(windows)
    ax.set_xlabel("Analysis window length")
    ax.set_ylabel("Normalised feature-importance share")
    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    _save_or_show(fig, out_path)
    return fig


def plot_modality_ablation_bars(
    table5_df: pd.DataFrame,
    title: str,
    out_path=None
):
    """
    Bar-chart visualisation of the targeted accelerometer analysis:
    Full versus No-ACC and ACC-only.
    """
    x = np.arange(len(table5_df))
    width = 0.35

    full_f1 = table5_df["Full_F1"].values
    condition_f1 = table5_df["Condition_F1"].values

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.bar(
        x - width / 2,
        full_f1,
        width,
        label="Full",
        color="#4C72B0",
        alpha=0.85
    )

    ax.bar(
        x + width / 2,
        condition_f1,
        width,
        label="Comparison condition",
        color="#DD8452",
        alpha=0.85
    )

    for i, sig in enumerate(table5_df["significant"]):
        if sig:
            y = max(full_f1[i], condition_f1[i]) + 0.02
            ax.text(
                i, y, "*",
                ha="center",
                va="bottom",
                fontsize=12
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        table5_df["Comparison"],
        rotation=20,
        ha="right"
    )

    ax.set_ylabel("RF macro F1 (LOSO)")
    ax.set_title(title)
    ax.set_ylim(0, 1.1)
    ax.legend()

    fig.tight_layout()
    _save_or_show(fig, out_path)

    return fig