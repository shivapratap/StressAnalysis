#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
permutation_test.py
===================

Subject-structure-preserving permutation test for the one-minute
Random Forest stress-task classification results.

The script evaluates:

E1:
    Relaxation, Physical, Cognitive, Emotional

E2:
    Physical, Cognitive, Emotional

For every permutation, class labels are independently permuted within
each subject. This preserves:

- the number of observations contributed by each subject;
- one observation per retained class per subject;
- the class balance;
- the LOSO grouping structure.

The complete final modelling pipeline is rerun for each permutation:

1. StandardScaler fitted on the outer-training subjects;
2. zero-variance filtering fitted on the outer-training subjects;
3. Pearson-correlation pruning fitted on the outer-training subjects;
4. ANOVA SelectKBest fitted on the outer-training subjects;
5. group-aware inner hyperparameter tuning;
6. Random Forest fitting and held-out-subject evaluation.

Outputs
-------
results/permutation_tests/
    permutation_E1.csv
    permutation_E1_summary.json
    permutation_E2.csv
    permutation_E2_summary.json

Usage
-----
Run both experiments with 1000 permutations:

    python permutation_test.py

Run only E1:

    python permutation_test.py --experiment E1

Run a smaller test run:

    python permutation_test.py --n-permutations 20

Disable inner hyperparameter tuning:

    python permutation_test.py --no-tune
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from core_pipeline import run_loso_experiment
from experiments import (
    WINDOW_FILES,
    load_window_data,
    E1_EXPECTED_CLASS_LABELS,
    E2_EXPECTED_CLASS_LABELS,
)


ANALYSIS_WINDOW = "1min"
K_FEATURES = 10
CORR_THRESHOLD = 0.95
DEFAULT_N_PERMUTATIONS = 1000
DEFAULT_SEED = 42
OUTPUT_DIR = Path("results") / "permutation_tests"


def permute_labels_within_subject(
    df: pd.DataFrame,
    rng: np.random.Generator,
    subject_col: str = "Subject",
    label_col: str = "Stress Stage",
) -> pd.DataFrame:
    """
    Independently permute the class labels within each subject.

    The feature rows and subject identifiers remain unchanged. Only the
    association between a subject's feature vectors and task labels is
    broken.

    Parameters
    ----------
    df
        Input one-minute dataframe.
    rng
        NumPy random-number generator.
    subject_col
        Subject identifier column.
    label_col
        Class-label column.

    Returns
    -------
    pandas.DataFrame
        Copy of df with within-subject permuted labels.
    """
    permuted = df.copy()

    for subject_id, subject_index in permuted.groupby(
        subject_col,
        sort=False,
    ).groups.items():
        row_indices = np.asarray(list(subject_index))
        original_labels = permuted.loc[row_indices, label_col].to_numpy()

        permuted.loc[row_indices, label_col] = rng.permutation(
            original_labels
        )

    return permuted


def extract_rf_macro_f1(result) -> float:
    """Return the mean subject-level RF macro-F1 from a LOSOResult."""
    summary = result.summary_df.set_index("model")

    if "rf" not in summary.index:
        raise KeyError("Random Forest result is absent.")

    return float(summary.loc["rf", "f1_mean"])


def run_rf_pipeline(
    df: pd.DataFrame,
    class_labels: list[str],
    tune: bool,
    label: str,
):
    """
    Run the final LOSO pipeline using only Random Forest.
    """
    return run_loso_experiment(
        df=df,
        k=K_FEATURES,
        feature_filter=None,
        tune=tune,
        models=["rf"],
        class_labels=class_labels,
        label=label,
        corr_threshold=CORR_THRESHOLD,
    )


def run_permutation_experiment(
    experiment_name: str,
    df: pd.DataFrame,
    class_labels: list[str],
    n_permutations: int,
    seed: int,
    tune: bool,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Run the observed and permuted one-minute RF analyses.

    The corrected empirical p-value is:

        p = (1 + number of permuted scores >= observed score)
            / (n_permutations + 1)
    """
    print("\n" + "=" * 72)
    print(f"Permutation test: {experiment_name}")
    print(f"Rows: {len(df)}")
    print(f"Subjects: {df['Subject'].nunique()}")
    print(f"Permutations: {n_permutations}")
    print(f"Inner tuning: {tune}")
    print("=" * 72)

    observed_result = run_rf_pipeline(
        df=df,
        class_labels=class_labels,
        tune=tune,
        label=f"{experiment_name} / observed",
    )
    observed_f1 = extract_rf_macro_f1(observed_result)

    print(f"Observed RF macro-F1: {observed_f1:.6f}")

    rng = np.random.default_rng(seed)
    permutation_rows = []

    for permutation_index in range(1, n_permutations + 1):
        permuted_df = permute_labels_within_subject(
            df=df,
            rng=rng,
        )

        permuted_result = run_rf_pipeline(
            df=permuted_df,
            class_labels=class_labels,
            tune=tune,
            label=(
                f"{experiment_name} / permutation "
                f"{permutation_index}"
            ),
        )

        permuted_f1 = extract_rf_macro_f1(permuted_result)

        permutation_rows.append(
            {
                "experiment": experiment_name,
                "permutation": permutation_index,
                "permuted_macro_f1": permuted_f1,
                "observed_macro_f1": observed_f1,
                "greater_than_or_equal_observed": (
                    permuted_f1 >= observed_f1
                ),
            }
        )

        print(
            f"\r{experiment_name}: "
            f"{permutation_index}/{n_permutations} permutations",
            end="",
            flush=True,
        )

    print()

    permutation_df = pd.DataFrame(permutation_rows)

    exceedances = int(
        permutation_df[
            "greater_than_or_equal_observed"
        ].sum()
    )

    empirical_p = (
        exceedances + 1
    ) / (
        n_permutations + 1
    )

    summary = {
        "experiment": experiment_name,
        "analysis_window": ANALYSIS_WINDOW,
        "model": "Random Forest",
        "n_subjects": int(df["Subject"].nunique()),
        "n_rows": int(len(df)),
        "n_classes": int(df["Stress Stage"].nunique()),
        "candidate_features": int(
            len(
                [
                    column
                    for column in df.columns
                    if column not in ("Subject", "Stress Stage")
                ]
            )
        ),
        "k_selected": K_FEATURES,
        "correlation_threshold": CORR_THRESHOLD,
        "inner_hyperparameter_tuning": tune,
        "permutation_scheme": (
            "Independent permutation of class labels within each subject"
        ),
        "n_permutations": n_permutations,
        "random_seed": seed,
        "observed_macro_f1": observed_f1,
        "mean_permuted_macro_f1": float(
            permutation_df["permuted_macro_f1"].mean()
        ),
        "std_permuted_macro_f1": float(
            permutation_df["permuted_macro_f1"].std(ddof=1)
        ),
        "maximum_permuted_macro_f1": float(
            permutation_df["permuted_macro_f1"].max()
        ),
        "n_permuted_scores_ge_observed": exceedances,
        "empirical_p_value": float(empirical_p),
        "p_value_formula": "(exceedances + 1) / (permutations + 1)",
    }

    return permutation_df, summary


def save_outputs(
    experiment_name: str,
    permutation_df: pd.DataFrame,
    summary: Dict,
) -> None:
    """Save the null distribution and summary metadata."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = (
        OUTPUT_DIR /
        f"permutation_{experiment_name}.csv"
    )
    json_path = (
        OUTPUT_DIR /
        f"permutation_{experiment_name}_summary.json"
    )

    permutation_df.to_csv(csv_path, index=False)

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"Saved permutation scores: {csv_path}")
    print(f"Saved summary: {json_path}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run subject-structure-preserving RF permutation tests "
            "for the one-minute E1 and E2 analyses."
        )
    )

    parser.add_argument(
        "--experiment",
        choices=["E1", "E2", "both"],
        default="both",
        help="Experiment to run. Default: both.",
    )

    parser.add_argument(
        "--n-permutations",
        type=int,
        default=DEFAULT_N_PERMUTATIONS,
        help=(
            "Number of label permutations. "
            f"Default: {DEFAULT_N_PERMUTATIONS}."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed. Default: {DEFAULT_SEED}.",
    )

    parser.add_argument(
        "--no-tune",
        action="store_true",
        help=(
            "Disable group-aware inner hyperparameter tuning. "
            "Do not use this option for the final manuscript test "
            "unless the Methods are changed accordingly."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    if args.n_permutations < 1:
        raise ValueError("--n-permutations must be at least 1.")

    tune = not args.no_tune

    if ANALYSIS_WINDOW not in WINDOW_FILES:
        raise KeyError(
            f"{ANALYSIS_WINDOW!r} is not configured in WINDOW_FILES."
        )

    one_minute_path = WINDOW_FILES[ANALYSIS_WINDOW]

    if args.experiment in ("E1", "both"):
        e1_df = load_window_data(
            one_minute_path,
            drop_relaxation=False,
        )

        e1_distribution, e1_summary = run_permutation_experiment(
            experiment_name="E1",
            df=e1_df,
            class_labels=E1_EXPECTED_CLASS_LABELS,
            n_permutations=args.n_permutations,
            seed=args.seed,
            tune=tune,
        )

        save_outputs(
            experiment_name="E1",
            permutation_df=e1_distribution,
            summary=e1_summary,
        )

    if args.experiment in ("E2", "both"):
        e2_df = load_window_data(
            one_minute_path,
            drop_relaxation=True,
        )

        e2_distribution, e2_summary = run_permutation_experiment(
            experiment_name="E2",
            df=e2_df,
            class_labels=E2_EXPECTED_CLASS_LABELS,
            n_permutations=args.n_permutations,
            seed=args.seed + 1,
            tune=tune,
        )

        save_outputs(
            experiment_name="E2",
            permutation_df=e2_distribution,
            summary=e2_summary,
        )


if __name__ == "__main__":
    main()

