#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stress Classification Pipeline
LOSO + Hyperparameter Tuning + Statistical Validation + Feature Stability

Fixes applied vs original:
  FIX 1 — Subject-wise normalisation moved INSIDE the LOSO loop.
           The scaler is fitted on 19 training subjects only and then
           applied (transform-only) to the held-out test subject.
           The old pre-loop subject_wise_normalization() is removed.

  FIX 2 — Inner GridSearchCV is now group-aware.
           tune_model() accepts groups_train and uses GroupKFold as the
           inner CV splitter. The GroupKFold object (not its generator) is
           passed to GridSearchCV, and groups are forwarded via gs.fit().
           This prevents the same subject appearing in both inner-train and
           inner-validation folds during hyperparameter selection.
"""

import numpy as np
import pandas as pd
import joblib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

# ML + Stats
from sklearn.model_selection import (
    LeaveOneGroupOut, GroupKFold, GridSearchCV, permutation_test_score
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
from sklearn.base import clone
from scipy.stats import wilcoxon, friedmanchisquare
from statsmodels.stats.multitest import multipletests
import scikit_posthocs as sp
from xgboost import XGBClassifier

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# CONFIGURATION
# ============================================================

PARAM_GRIDS = {
    "logreg": {"C": [0.01, 0.1, 1.0]},
    "rf":     {"n_estimators": [100, 200], "max_depth": [None, 5]},
    "svm":    {"C": [0.1, 1.0, 10.0], "gamma": ["scale", "auto"]},
    "xgb":    {"learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
}

BASE_MODELS = {
    "logreg": LogisticRegression(max_iter=1000),
    "rf":     RandomForestClassifier(random_state=42),
    "svm":    SVC(kernel="rbf", probability=True),
    "xgb":    XGBClassifier(
        n_estimators=200, subsample=0.8,
        colsample_bytree=0.8, eval_metric="mlogloss", random_state=42
    ),
}


# ============================================================
# 1. LABEL ENCODING
# ============================================================

def encode_labels(df, label_col="Stress Stage"):
    """Return label-encoded y array and the fitted LabelEncoder."""
    le = LabelEncoder()
    y = le.fit_transform(df[label_col])
    return y, le


# ============================================================
# 2. FEATURE SELECTION HELPERS
# ============================================================

def apply_variance_filter(X_train, X_test):
    """
    Remove zero-variance features. Fitted on training data only.
    Returns filtered arrays and the fitted VarianceThreshold selector.
    """
    vt = VarianceThreshold(0.0)
    X_train_vt = vt.fit_transform(X_train)
    X_test_vt  = vt.transform(X_test)
    return X_train_vt, X_test_vt, vt


def apply_kbest(X_train, y_train, X_test, k, feature_names, vt_support):
    """
    Select the top-k features by ANOVA F-score.

    k can be:
      - int   → absolute number of features.
      - float in (0, 1) → proportion of available features, e.g. 0.08
        selects the top 8 % of the post-variance-filter pool.

    Using a proportion is important for fair ablation comparisons: an
    absolute k=10 out of 245 features (4 %) is NOT comparable to k=10
    out of 70 HR/EDA features (14 %). With k as a proportion, all
    conditions select an equivalent fraction of their own pool.

    Fitted on training data only; transform applied to both splits.
    """
    n_available = X_train.shape[1]
    if isinstance(k, float) and 0.0 < k < 1.0:
        k_actual = max(1, int(round(k * n_available)))
    else:
        k_actual = min(int(k), n_available)

    selector    = SelectKBest(score_func=f_classif, k=k_actual)
    X_train_fs  = selector.fit_transform(X_train, y_train)
    X_test_fs   = selector.transform(X_test)
    selected    = np.array(feature_names)[vt_support][selector.get_support(indices=True)]
    return X_train_fs, X_test_fs, selected


# ============================================================
# 3. MODEL TUNING  (FIX 2 applied here)
# ============================================================

def tune_model(name, X_train, y_train, groups_train, n_inner_splits=5):
    """
    Run a small GridSearchCV on the training fold with group-aware inner CV.

    FIX 2 — two changes from the original:
      (a) cv=GroupKFold(n_splits) is passed as an object, NOT as a
          pre-materialised generator. GridSearchCV calls .split() internally
          for each hyperparameter combination; a generator would be exhausted
          after the first combination and silently produce zero folds for all
          subsequent ones.
      (b) groups=groups_train is forwarded to gs.fit() so that GroupKFold
          can route samples correctly. This prevents the same subject from
          appearing in both inner-train and inner-validation folds.

    Falls back to a plain fitted base model when the training fold is too
    small for any meaningful inner CV (< n_splits * 2 samples).
    """
    base     = clone(BASE_MODELS[name])   # fresh unfitted copy every call
    grid     = PARAM_GRIDS[name]
    n_groups = len(np.unique(groups_train))
    n_splits = min(n_inner_splits, n_groups)

    if len(X_train) < n_splits * 2:
        base.fit(X_train, y_train)
        return base

    inner_cv = GroupKFold(n_splits=n_splits)   # object, not generator

    gs = GridSearchCV(
        base,
        grid,
        cv=inner_cv,           # (a) pass the splitter object
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    gs.fit(X_train, y_train, groups=groups_train)  # (b) forward groups
    return gs.best_estimator_


# ============================================================
# 4. FEATURE IMPORTANCE EXTRACTION
# ============================================================

def extract_importances(model_name, model, n_features):
    if model_name in ("rf", "xgb"):
        return model.feature_importances_
    if model_name == "logreg":
        return np.abs(model.coef_).mean(axis=0)
    return np.zeros(n_features)   # SVM (RBF) has no direct importance


# ============================================================
# 5. STATISTICS & CONFIDENCE INTERVALS
# ============================================================

def bootstrap_ci(scores, n_boot=1000, alpha=0.05):
    """Bootstrap confidence interval. Returns (mean, lower, upper)."""
    scores     = np.array(scores)
    boot_means = [
        np.random.choice(scores, size=len(scores), replace=True).mean()
        for _ in range(n_boot)
    ]
    lo, hi = (alpha / 2) * 100, (1 - alpha / 2) * 100
    return scores.mean(), np.percentile(boot_means, lo), np.percentile(boot_means, hi)


def bootstrap_diff_ci(a, b, n_boot=1000, alpha=0.05):
    """Bootstrap CI for paired difference (a − b)."""
    diff       = np.array(a) - np.array(b)
    boot_means = [
        np.random.choice(diff, size=len(diff), replace=True).mean()
        for _ in range(n_boot)
    ]
    lo, hi = (alpha / 2) * 100, (1 - alpha / 2) * 100
    return np.percentile(boot_means, lo), np.percentile(boot_means, hi)


def cohens_d_paired(a, b):
    diff = np.array(a) - np.array(b)
    return diff.mean() / (diff.std(ddof=1) + 1e-8)


def compute_feature_stability(feature_sets):
    """Mean Jaccard similarity across all pairs of per-fold selected feature sets."""
    scores = [
        len(a & b) / len(a | b)
        for a, b in combinations(feature_sets, 2)
    ]
    return np.mean(scores)


# ============================================================
# 6. STATISTICAL TESTS
# ============================================================

def friedman_test(fold_scores, metric="f1"):
    data    = [scores[metric] for scores in fold_scores.values()]
    stat, p = friedmanchisquare(*data)
    print(f"\nFriedman Test ({metric}): stat={stat:.4f}, p={p:.4f}")
    return data, list(fold_scores.keys())


def nemenyi_test(data, model_names):
    df     = pd.DataFrame(np.array(data).T, columns=model_names)
    result = sp.posthoc_nemenyi_friedman(df)
    print("\nNemenyi Post-hoc:\n", result)
    return result


def wilcoxon_comparison(scores_a, scores_b, name_a, name_b):
    stat, p = wilcoxon(scores_a, scores_b)
    return {
        "comparison": f"{name_a} vs {name_b}",
        "p_value":    p,
        "mean_a":     np.mean(scores_a),
        "mean_b":     np.mean(scores_b),
    }


def ablation_stats(experiments, model="rf", metric="f1"):
    """
    Paired Wilcoxon + Cohen's d + Holm correction across ablation conditions.
    experiments: dict of {name: fold_scores_dict}
    """
    names  = list(experiments.keys())
    scores = {n: experiments[n][model][metric] for n in names}
    rows   = []

    for i in range(1, len(names)):
        a, b = names[0], names[i]
        res  = wilcoxon_comparison(scores[a], scores[b], a, b)
        res["cohens_d"] = cohens_d_paired(scores[a], scores[b])
        res["ci_diff"]  = bootstrap_diff_ci(scores[a], scores[b])
        rows.append(res)

    df_stats = pd.DataFrame(rows)
    reject, p_adj, _, _ = multipletests(df_stats["p_value"], method="holm")
    df_stats["p_adj"]       = p_adj
    df_stats["significant"] = reject
    return df_stats


def run_permutation_test(model, X, y, groups, n_permutations=200):
    logo = LeaveOneGroupOut()
    score, _, pvalue = permutation_test_score(
        model, X, y,
        cv=logo.split(X, y, groups),
        n_permutations=n_permutations,
        scoring="f1_macro",
        n_jobs=-1,
    )
    print(f"\nPermutation Test: Score={score:.4f}, p={pvalue:.5f}")
    return score, pvalue


# ============================================================
# 7. LOSO EXPERIMENT  (FIX 1 applied here)
# ============================================================

def run_loso_experiment(df, k=10, feature_filter=None, tune=True):
    """
    LOSO cross-validation with leak-free normalisation and group-aware
    inner hyperparameter tuning.

    FIX 1 — Normalisation is now performed INSIDE the LOSO loop:
      • A StandardScaler is fitted on the 19 training subjects only.
      • It is then applied (transform, not fit_transform) to the held-out
        test subject.
      • The old subject_wise_normalization() pre-loop call is gone.

      Why this matters: fitting a scaler on all 20 subjects before the
      loop means the test subject's own samples contributed to the scaling
      statistics before evaluation — a form of data leakage. The new design
      also preserves population-level feature distributions, which is more
      appropriate for a subject-independence claim than per-subject z-scoring.

    FIX 2 — tune_model() now receives groups_train and uses GroupKFold
      internally (see tune_model docstring for details).

    Returns
    -------
    summary_df         : per-model accuracy / F1 with bootstrap CI
    feature_df         : feature selection frequency across folds
    importance_df      : mean / std importance per feature
    fold_scores        : raw per-fold {model: {acc: [...], f1: [...]}}
    subject_scores     : per-subject per-model scores
    stability          : mean Jaccard feature stability
    all_preds          : {model: {y_true: [...], y_pred: [...]}}
    """
    if feature_filter is not None:
        df = feature_filter(df)

    feature_cols = [c for c in df.columns if c not in ("Subject", "Stress Stage")]
    X_raw        = df[feature_cols].values
    groups       = df["Subject"].values
    y, _         = encode_labels(df)

    logo = LeaveOneGroupOut()

    fold_scores      = defaultdict(lambda: {"acc": [], "f1": []})
    subject_scores   = defaultdict(lambda: defaultdict(dict))
    feature_counts   = defaultdict(int)
    feature_sets     = []
    importance_store = defaultdict(list)
    all_preds        = defaultdict(lambda: {"y_true": [], "y_pred": []})

    for train_idx, test_idx in logo.split(X_raw, y, groups):

        subject_id              = groups[test_idx][0]
        X_train_raw, X_test_raw = X_raw[train_idx], X_raw[test_idx]
        y_train,     y_test     = y[train_idx],     y[test_idx]
        groups_train            = groups[train_idx]

        # ------------------------------------------------------------------
        # FIX 1: Normalise INSIDE the fold.
        # Scaler is fitted on training subjects → applied to test subject.
        # ------------------------------------------------------------------
        scaler        = StandardScaler()
        X_train_sc    = scaler.fit_transform(X_train_raw)
        X_test_sc     = scaler.transform(X_test_raw)   # transform only

        # Variance filter (fitted on training data)
        X_train_vt, X_test_vt, vt = apply_variance_filter(X_train_sc, X_test_sc)

        # Feature selection (fitted on training data)
        X_train_fs, X_test_fs, selected = apply_kbest(
            X_train_vt, y_train, X_test_vt,
            k, feature_cols, vt.get_support()
        )

        feature_sets.append(set(selected))
        for f in selected:
            feature_counts[f] += 1

        # Train / predict per model
        for name in BASE_MODELS:

            if tune:
                # FIX 2: pass groups_train for group-aware inner CV
                model = tune_model(name, X_train_fs, y_train, groups_train)
            else:
                model = clone(BASE_MODELS[name])
                model.fit(X_train_fs, y_train)

            y_pred = model.predict(X_test_fs)

            fold_scores[name]["acc"].append(accuracy_score(y_test, y_pred))
            fold_scores[name]["f1"].append(
                f1_score(y_test, y_pred, average="macro")
            )
            subject_scores[name][subject_id] = {
                "acc": fold_scores[name]["acc"][-1],
                "f1":  fold_scores[name]["f1"][-1],
            }

            all_preds[name]["y_true"].extend(y_test)
            all_preds[name]["y_pred"].extend(y_pred)

            importances = extract_importances(name, model, X_train_fs.shape[1])
            for f, imp in zip(selected, importances):
                importance_store[f].append(imp)

    # --- Summary table ---
    summary_rows = []
    for name in BASE_MODELS:
        acc_mean, acc_lo, acc_hi = bootstrap_ci(fold_scores[name]["acc"])
        f1_mean,  f1_lo,  f1_hi  = bootstrap_ci(fold_scores[name]["f1"])
        summary_rows.append({
            "model":         name,
            "accuracy_mean": acc_mean,
            "accuracy_ci":   (acc_lo, acc_hi),
            "f1_mean":       f1_mean,
            "f1_ci":         (f1_lo, f1_hi),
        })
    summary_df = pd.DataFrame(summary_rows)

    # --- Feature frequency & importance ---
    n_folds    = len(np.unique(groups))
    feature_df = pd.DataFrame({
        "feature":   list(feature_counts.keys()),
        "frequency": [c / n_folds for c in feature_counts.values()],
    }).sort_values("frequency", ascending=False).reset_index(drop=True)

    importance_df = pd.DataFrame({
        "feature":         list(importance_store.keys()),
        "importance_mean": [np.mean(v) for v in importance_store.values()],
        "importance_std":  [np.std(v)  for v in importance_store.values()],
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    stability = compute_feature_stability(feature_sets)

    return (
        summary_df, feature_df, importance_df,
        fold_scores, subject_scores, stability, all_preds
    )


# ============================================================
# 8. FINAL RF — RETRAIN ON ALL SUBJECTS & SAVE
# ============================================================

def select_consensus_features(feature_df, threshold=0.5):
    """
    Return features selected in at least `threshold` fraction of LOSO folds.
    Falls back to the top-10 by frequency if nothing clears the threshold.
    """
    consensus = feature_df[feature_df["frequency"] >= threshold]["feature"].tolist()
    if not consensus:
        consensus = feature_df.head(10)["feature"].tolist()
    return consensus


def train_final_rf(df, feature_names, tune=True, n_inner_splits=5):
    """
    Retrain a single RF on ALL subjects using `feature_names`.
    Normalisation uses all subjects (no held-out set exists at this stage).
    If tune=True, runs a GridSearchCV with StratifiedKFold (no groups needed
    here because this is a deployment model, not an evaluation).
    """
    y, le = encode_labels(df)
    X     = StandardScaler().fit_transform(df[feature_names].values)

    base_rf = clone(BASE_MODELS["rf"])

    if tune:
        gs = GridSearchCV(
            base_rf,
            PARAM_GRIDS["rf"],
            cv=min(n_inner_splits, len(np.unique(y))),
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X, y)
        model = gs.best_estimator_
        print(f"\nFinal RF best params: {gs.best_params_}")
    else:
        base_rf.fit(X, y)
        model = base_rf

    return model, le


def save_rf_model(model, le, feature_names, out_dir="saved_model", segment_label="2min"):
    """
    Persist the final RF and all metadata needed for inference.

    Saves
    -----
    rf_model_<segment_label>.joblib   — fitted RandomForestClassifier
    rf_metadata_<segment_label>.json  — feature list, class labels, segment tag
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model_path    = out_path / f"rf_model_{segment_label}.joblib"
    metadata_path = out_path / f"rf_metadata_{segment_label}.json"

    joblib.dump(model, model_path)

    metadata = {
        "segment_label": segment_label,
        "feature_names": list(feature_names),
        "class_labels":  list(le.classes_),
        "n_features":    len(feature_names),
        "n_estimators":  model.n_estimators,
        "max_depth":     model.max_depth,
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nModel saved  → {model_path}")
    print(f"Metadata     → {metadata_path}")
    return model_path, metadata_path


def load_rf_model(out_dir="saved_model", segment_label="2min"):
    """
    Load a previously saved RF model and its metadata.

    Returns
    -------
    model    : fitted RandomForestClassifier
    metadata : dict with feature_names, class_labels, etc.

    Usage
    -----
    model, meta = load_rf_model(segment_label="2min")
    X_new = StandardScaler().fit_transform(df[meta["feature_names"]].values)
    predictions = model.predict(X_new)
    """
    out_path = Path(out_dir)
    model    = joblib.load(out_path / f"rf_model_{segment_label}.joblib")
    with open(out_path / f"rf_metadata_{segment_label}.json") as f:
        metadata = json.load(f)
    print(
        f"Loaded RF ({segment_label}): {metadata['n_features']} features, "
        f"classes={metadata['class_labels']}"
    )
    return model, metadata


# ============================================================
# 9. ABLATION FEATURE FILTERS
# ============================================================

def remove_acc(df):
    return df[[c for c in df.columns if "Acc" not in c]]

def remove_temp(df):
    return df[[c for c in df.columns if "Temp" not in c]]

def only_hr_eda(df):
    keep = ["Subject", "Stress Stage"] + [
        c for c in df.columns if "HR" in c or "EDA" in c
    ]
    return df[keep]


# ============================================================
# 10. REPORTING
# ============================================================

def format_ci(mean, ci_tuple):
    return f"{mean:.3f} ({ci_tuple[0]:.3f}–{ci_tuple[1]:.3f})"


def build_performance_table(experiments):
    """
    experiments: dict of {label: run_loso_experiment() result tuple}
    """
    rows = []
    for exp_name, result in experiments.items():
        summary_df = result[0]
        for _, row in summary_df.iterrows():
            rows.append({
                "Experiment": exp_name,
                "Model":      row["model"].upper(),
                "Accuracy":   format_ci(row["accuracy_mean"], row["accuracy_ci"]),
                "F1-Macro":   format_ci(row["f1_mean"], row["f1_ci"]),
            })
    return pd.DataFrame(rows).sort_values(["Experiment", "Model"])


def print_performance_table(results_df):
    print("\n============= MODEL PERFORMANCE (mean, 95% CI) =============\n")
    print(results_df.to_string(index=False))
    print("\n--- LaTeX ---\n")
    print(results_df.to_latex(index=False))


# ============================================================
# 11. VISUALIZATION
# ============================================================

def plot_boxplots(fold_scores_map, metric="f1"):
    """Box-plot of per-fold scores across experiments and models."""
    fig, axes = plt.subplots(
        1, len(fold_scores_map),
        figsize=(5 * len(fold_scores_map), 5),
        sharey=True,
    )
    if len(fold_scores_map) == 1:
        axes = [axes]

    for ax, (exp_name, fold_scores) in zip(axes, fold_scores_map.items()):
        data   = [fold_scores[m][metric] for m in fold_scores]
        labels = list(fold_scores.keys())
        ax.boxplot(data, labels=labels)
        ax.set_title(exp_name)
        ax.set_ylabel(metric.upper() if ax == axes[0] else "")
        ax.grid(True, alpha=0.4)

    fig.suptitle("Model Comparison — LOSO Scores", fontsize=13)
    plt.tight_layout()
    plt.savefig("boxplots.png", dpi=150)
    plt.show()


def plot_confusion_matrices(all_preds_map, label_names=None):
    """
    Normalised confusion matrices for every (experiment, model) combination.
    all_preds_map: {exp_name: all_preds}
    all_preds    : {model_name: {y_true: [...], y_pred: [...]}}
    """
    model_names = list(next(iter(all_preds_map.values())).keys())
    n_exp       = len(all_preds_map)
    n_model     = len(model_names)

    fig, axes = plt.subplots(n_exp, n_model, figsize=(4 * n_model, 4 * n_exp))

    if n_exp == 1:
        axes = [axes]
    if n_model == 1:
        axes = [[row] for row in axes]

    for row_idx, (exp_name, all_preds) in enumerate(all_preds_map.items()):
        for col_idx, model_name in enumerate(model_names):
            ax     = axes[row_idx][col_idx]
            y_true = all_preds[model_name]["y_true"]
            y_pred = all_preds[model_name]["y_pred"]
            cm     = confusion_matrix(y_true, y_pred, normalize="true")
            labels = label_names if label_names else np.unique(y_true)
    
            sns.heatmap(
                cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                ax=ax, cbar=False,
            )
    
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0, va="center")
    
            ax.set_title(f"{exp_name} — {model_name.upper()}", fontsize=9)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True" if col_idx == 0 else "")

    fig.suptitle("Normalised Confusion Matrices (LOSO aggregated)", fontsize=13)
    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=150)
    plt.show()


def plot_f1_ci(summary_map):
    """Bar chart of macro F1 with 95% CI error bars per experiment / model."""
    all_rows = []
    for exp, result in summary_map.items():
        df = result[0]
        for _, row in df.iterrows():
            all_rows.append({
                "Experiment": exp,
                "Model":      row["model"].upper(),
                "F1":         row["f1_mean"],
                "CI_lo":      row["f1_mean"] - row["f1_ci"][0],
                "CI_hi":      row["f1_ci"][1] - row["f1_mean"],
            })
    plot_df = pd.DataFrame(all_rows)

    experiments = plot_df["Experiment"].unique()
    models      = plot_df["Model"].unique()
    x           = np.arange(len(models))
    width       = 0.8 / len(experiments)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, exp in enumerate(experiments):
        sub = plot_df[plot_df["Experiment"] == exp].set_index("Model").reindex(models)
        err = [sub["CI_lo"].values, sub["CI_hi"].values]
        ax.bar(x + i * width, sub["F1"], width, label=exp,
               yerr=err, capsize=4, alpha=0.85)

    ax.set_xticks(x + width * (len(experiments) - 1) / 2)
    ax.set_xticklabels(models)
    ax.set_ylabel("Macro F1")
    ax.set_title("Macro F1 with 95% Bootstrap CI")
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig("f1_ci_bars.png", dpi=150)
    plt.show()

# ============================================================
# Compiling Subject Scores
# ============================================================
def subject_scores_to_df(subject_scores, experiment_name):
    rows = []

    for model, subjects in subject_scores.items():
        for subject, metrics in subjects.items():
            rows.append({
                "Experiment": experiment_name,
                "Model": model,
                "Subject": subject,
                "Accuracy": metrics["acc"],
                "F1": metrics["f1"]
            })

    return pd.DataFrame(rows)

def plot_subject_heatmap(df, model="rf"):
    df_model = df[df["Model"] == model]

    pivot = df_model.pivot(index="Subject", columns="Experiment", values="F1")

    plt.figure(figsize=(8,6))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis")
    plt.title(f"Subject-wise F1 Heatmap ({model.upper()})")
    plt.show()

# ============================================================
# 12. MAIN
# ============================================================

pd.set_option("display.max_rows",    None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width",       1000)

drop_relaxation = False

def main():
    # --- Load data (NO pre-loop normalisation) ---
    # FIX 1: subject_wise_normalization() is intentionally removed.
    # Normalisation happens inside run_loso_experiment() per fold.
    df = pd.read_csv("clean_df_1mins.csv")
    
    if drop_relaxation:
        print("Dropping Relaxation Phase:")
        df = df[df["Stress Stage"] != 1]

    # k=10 absolute features per LOSO fold.
    # For ablation comparisons across pools of different sizes, switch to
    # a float (e.g. k=0.08) so all conditions select the same proportion.
    K = 10

    # --- LOSO experiments ---
    experiments = {
        "Full":    run_loso_experiment(df, k=K, tune=True),
        "No_Acc":  run_loso_experiment(df, k=K, feature_filter=remove_acc,  tune=True),
        "No_Temp": run_loso_experiment(df, k=K, feature_filter=remove_temp, tune=True),
        "HR_EDA":  run_loso_experiment(df, k=K, feature_filter=only_hr_eda, tune=True),
    }

    # Unpack Full experiment for downstream use
    (
        full_res, full_feat, full_imp,
        full_scores, full_subj, full_stab, full_preds
    ) = experiments["Full"]
    
    (
        no_acc_res, no_acc_feat, no_acc_imp,
        no_acc_scores, no_acc_subj, no_acc_stab, no_acc_preds
    ) = experiments["No_Acc"]
    
    (
        hr_eda_res, hr_eda_feat, hr_eda_imp,
        hr_eda_scores, hr_eda_subj, hr_eda_stab, hr_eda_preds
    ) = experiments["HR_EDA"]

    # --- Performance table ---
    perf_table = build_performance_table(experiments)
    print(perf_table)
    
    # print_performance_table(perf_table)

    print("\n=== FULL: Feature Stability (Jaccard) ===", f"{full_stab:.4f}")

    # --- Statistical tests (Friedman + Nemenyi per experiment) ---
    for exp_name, result in experiments.items():
        _, _, _, fold_scores, *_ = result
        print(f"\n--- {exp_name} ---")
        data, model_names = friedman_test(fold_scores, metric="f1")
        nemenyi_test(data, model_names)

    # --- Ablation statistics (RF, macro F1) ---
    ablation_fold_scores = {k: v[3] for k, v in experiments.items()}
    df_ablation = ablation_stats(ablation_fold_scores, model="rf", metric="f1")
    print("\n=== ABLATION STATISTICS (RF) ===")
    print(
        df_ablation[[
            "comparison", "mean_a", "mean_b",
            "p_adj", "cohens_d", "ci_diff", "significant"
        ]]
    )

    # --- Permutation test (RF, full feature set, 1000 permutations) ---
    # NOTE: X is NOT pre-normalised here; permutation_test_score does not
    # support a pipeline with group-aware inner CV easily. For a strict
    # evaluation, wrap the scaler + selector + RF in a Pipeline and pass
    # that to permutation_test_score instead.
    X_perm      = df.drop(columns=["Subject", "Stress Stage"]).values
    y_perm, _   = encode_labels(df)
    groups_perm = df["Subject"].values

    score, pvalue = run_permutation_test(
        RandomForestClassifier(random_state=42),
        X_perm, y_perm, groups_perm,
        n_permutations=1000,
    )
    
    # ============================================================
    # Checking Subject Variability
    # ============================================================

    df_full_subj = subject_scores_to_df(full_subj, "Full")
    df_noacc_subj = subject_scores_to_df(no_acc_subj, "No_Acc")
    df_hreda_subj = subject_scores_to_df(hr_eda_subj, "HR_EDA")

    df_subjects = pd.concat([df_full_subj, df_noacc_subj, df_hreda_subj])

    
    plot_subject_heatmap(df_subjects, model="rf")
    plot_subject_heatmap(df_subjects, model="xgb")
    plot_subject_heatmap(df_subjects, model="logreg")
    plot_subject_heatmap(df_subjects, model="svm")
    

    # --- Plots ---
    plot_f1_ci(experiments)
    
    if drop_relaxation:
        plot_confusion_matrices(
            {"Full": full_preds},
            label_names=["Physical", "Cognitive", "Emotional"]
            )
    else:
    
        plot_confusion_matrices(
            {"Full": full_preds},
            label_names=["Relaxation", "Physical", "Cognitive", "Emotional"]
            )

    plot_boxplots({k: v[3] for k, v in experiments.items()}, metric="f1")

    # --- Final RF: retrain on all subjects, save for deployment ---
    consensus_features = select_consensus_features(full_feat, threshold=0.5)
    print(f"\nConsensus features ({len(consensus_features)}): {consensus_features}")

    final_rf, label_encoder = train_final_rf(
        df, feature_names=consensus_features, tune=True
    )

    save_rf_model(
        final_rf, label_encoder, consensus_features,
        out_dir="saved_model",
        segment_label="2min",
    )

    return experiments, final_rf, consensus_features


if __name__ == "__main__":
    main()