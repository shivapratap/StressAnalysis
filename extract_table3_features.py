#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_table3_features.py

Purpose
-------
The raw feature-extraction files (569 columns: 2 ID columns + 567 feature
columns) contain two distinct groups of features:

  (a) 245 columns = 35 named features x 7 channels, corresponding exactly
      to the categories described in Table 3 of the manuscript (26
      time-domain features + 9 frequency-domain features, with no
      frequency-band subdivision).

  (b) 322 additional columns = EEG-style frequency-SUB-BAND variants
      (alpha / beta / delta / theta / "other" bands, plus fd_bandPower),
      computed for the same 8 frequency-domain statistics. These are not
      described anywhere in the manuscript, and for signals resampled to
      1 Hz (Nyquist = 0.5 Hz) most EEG-band definitions (alpha ~8-13 Hz,
      beta ~13-30 Hz, theta ~4-8 Hz) fall outside the representable
      spectrum, which is consistent with the very high zero-variance drop
      counts seen for these columns during cleanup.

This script extracts ONLY group (a) -- the 245 columns matching Table 3 --
by NAME, identically from each of the six raw per-window files. Because
group (a) column names are identical across all six raw files (verified by
the earlier diagnostic), this produces a FIXED 245-column candidate pool
for every window, with no data-dependent (variance/correlation-based)
filtering and no per-window inconsistency.

The output files are intended to REPLACE clean_df_<window>.csv as the
input to the downstream LOSO + within-fold ANOVA SelectKBest(10) +
classifier pipeline.

Feature-name x channel construction
------------------------------------
TIME_DOMAIN_FEATURES (26 names) and FREQ_DOMAIN_FEATURES (9 names) are
combined with CHANNELS (7 names) as "<feature>_<channel>", e.g.
"maximum_Acc-1", "fd_kurtosis_HR", "spectralEntropy_Temp".

If your raw column names use a different separator or ordering (e.g.
"Acc-1_maximum" instead of "maximum_Acc-1"), the EXPECTED_COLUMNS list
built below will not match, and the script will report all 245 names as
missing for every window. In that case, inspect
feature_pipeline_diagnosis_survival_matrix.csv to confirm the exact
naming convention and adjust COLUMN_NAME_TEMPLATE accordingly.

Usage
-----
1. Edit RAW_FILES to point to your six raw (569-column) extraction files.
2. Edit ID_COLS, CHANNELS, COLUMN_NAME_TEMPLATE if needed (defaults below
   match the naming convention observed in
   feature_pipeline_diagnosis_survival_matrix.csv).
3. Run:
       python extract_table3_features.py

Outputs
-------
- fixed245_<window>.csv for each window (ID columns + 245 feature columns,
  same 245 column names and order in every file).
- Console report: for each window, how many of the 245 expected columns
  were found, and a list of any missing names (should be empty if the
  naming convention matches).
- fixed245_missing_report.txt: full list of any missing expected column
  names per window, for debugging.

Requirements
------------
    Python >= 3.8, pandas
"""


import os
import pandas as pd

# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------

# Map window label -> path to the RAW (569-column) extraction file.


PATH = "/Users/shivangayathri/Library/CloudStorage/OneDrive-Amritauniversity/MyStudents/Gowtham/Working/Data/"

# Original file names
_FILES = {
    "30s":  "data_30secs.xlsx",
    "1min": "data_1min.xlsx",
    "2min": "data_2mins.xlsx",
    "3min": "data_3mins.xlsx",
    "4min": "data_4mins.xlsx",
    "5min": "data_5mins.xlsx",
}

# Automatically prepend the path to every item
RAW_FILES = {key: os.path.join(PATH, filename) for key, filename in _FILES.items()}

ID_COLS = ["Subject", "Stress Stage"]

# The 26 time-domain feature names from Table 3
# (12 linear-statistical + 8 nonlinear/fractal + 6 entropy).
TIME_DOMAIN_FEATURES = [
    "maximum", "minimum", "mean", "median",
    "standardDeviation", "variance", "kurtosis", "skewness",
    "numberOfZeroCrossing",
    "positiveToNegativeSampleRatio", "positiveToNegativePeakRatio",
    "meanAbsoluteValue",
    "lempelZivComplexity",
    "hjorthMobility", "hjorthComplexity",
    "fisherInfo",
    "petrosianFd", "katzFd", "higuchiFd",
    "detrendedFluctuation",
    "approximateEntropy", "sampleEntropy", "permutationEntropy",
    "singularValueDecompositionEntropy", "shannonEntropy", "renyiEntropy",
]

# The 9 frequency-domain feature names from Table 3
# (8 linear-statistical applied to frequency components + spectral entropy).
# These are the BASE (non band-specific) "fd_*" columns only -- band-suffixed
# variants (e.g. fd_kurtosis_alpha_*) and fd_bandPower_* are deliberately
# excluded.
FREQ_DOMAIN_FEATURES = [
    "fd_maximum", "fd_minimum", "fd_mean", "fd_median",
    "fd_standardDeviation", "fd_variance", "fd_kurtosis", "fd_skewness",
    "spectralEntropy",
]

# The 7 channels: triaxial accelerometer (Acc-1/2/3), EDA, HR, SpO2, and
# skin temperature (Temp). Edit if your channel suffixes differ.
CHANNELS = ["Acc-1", "Acc-2", "Acc-3", "EDA", "HR", "SpO2", "Temp"]

# Template used to build each expected column name from a feature name and
# a channel name. The observed convention is "<feature>_<channel>".
COLUMN_NAME_TEMPLATE = "{feature}_{channel}"

OUT_PREFIX = "fixed245"

# ---------------------------------------------------------------------
# 2. BUILD THE EXPECTED 245-COLUMN LIST
# ---------------------------------------------------------------------


def build_expected_columns() -> list:
    """
    Build the ordered list of 245 expected column names
    (35 feature names x 7 channels), in feature-major order
    (all channels for maximum, then all channels for minimum, etc.).

    Returns
    -------
    list of str, length 245.
    """
    all_features = TIME_DOMAIN_FEATURES + FREQ_DOMAIN_FEATURES
    assert len(all_features) == 35, (
        f"Expected 35 feature names, got {len(all_features)}"
    )
    expected = []
    for feature in all_features:
        for channel in CHANNELS:
            expected.append(
                COLUMN_NAME_TEMPLATE.format(feature=feature, channel=channel)
            )
    assert len(expected) == 245, (
        f"Expected 245 columns (35 x 7), got {len(expected)}"
    )
    return expected


# ---------------------------------------------------------------------
# 3. MAIN
# ---------------------------------------------------------------------


def main():
    expected_cols = build_expected_columns()
    print(f"Expecting {len(expected_cols)} feature columns "
          f"({len(TIME_DOMAIN_FEATURES)} time-domain + "
          f"{len(FREQ_DOMAIN_FEATURES)} frequency-domain) "
          f"x {len(CHANNELS)} channels.\n")

    missing_report_lines = []
    any_missing_anywhere = False

    for label, path in RAW_FILES.items():
        df = pd.read_excel(path)

        missing_ids = [c for c in ID_COLS if c not in df.columns]
        if missing_ids:
            raise ValueError(
                f"[{label}] expected ID columns not found: {missing_ids}. "
                f"Available columns (first 10): {list(df.columns[:10])}"
            )

        present = [c for c in expected_cols if c in df.columns]
        missing = [c for c in expected_cols if c not in df.columns]

        print(f"[{label}] {len(present)}/245 expected columns found"
              + (f", {len(missing)} MISSING" if missing else " -- OK"))

        if missing:
            any_missing_anywhere = True
            missing_report_lines.append(f"[{label}] missing {len(missing)}:")
            missing_report_lines.extend(f"    {c}" for c in missing)

        out_df = df[ID_COLS + present].copy()
        out_path = f"{OUT_PREFIX}_{label}.csv"
        out_df.to_csv(out_path, index=False)
        print(f"        -> wrote {out_df.shape[1]} columns "
              f"({out_df.shape[0]} rows) to {out_path}")

    if missing_report_lines:
        report_path = f"{OUT_PREFIX}_missing_report.txt"
        with open(report_path, "w") as f:
            f.write("\n".join(missing_report_lines))
        print(f"\n[NOTE] Some expected columns were missing in at least one "
              f"window. Details written to {report_path}.")
        print("This likely means the naming convention (CHANNELS / "
              "COLUMN_NAME_TEMPLATE / feature-name spellings) needs "
              "adjusting -- check the missing names against the actual "
              "raw columns and update the configuration at the top of "
              "this script.")
    else:
        print("\nAll 245 expected columns were found in all six windows. "
              "The fixed245_<window>.csv files contain identical column "
              "sets and are ready for the LOSO + SelectKBest pipeline.")

    if not any_missing_anywhere:
        # Final identical-columns sanity check across all six output files
        col_sets = []
        for label in RAW_FILES:
            out_df = pd.read_csv(f"{OUT_PREFIX}_{label}.csv", nrows=0)
            col_sets.append(set(out_df.columns) - set(ID_COLS))
        identical = all(s == col_sets[0] for s in col_sets)
        print(f"\nFeature-column sets identical across all six windows? "
              f"{identical}")


if __name__ == "__main__":
    main()