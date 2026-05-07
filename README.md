# Multimodal Wearable Stress Classification Across Temporal Windows

This repository contains the analysis pipeline for a multimodal physiological stress-classification study using subject-independent machine learning. The project evaluates whether shorter wearable-sensor windows can support reliable multi-class stress classification and investigates which physiological modalities and features drive performance across different temporal windows.

The workflow is designed for a manuscript-style analysis, with emphasis on reproducibility, leakage-safe validation, ablation testing, statistical comparison, and feature-drift interpretation.

---

## Repository overview

The repository currently contains three main analysis components:

| File                    | Purpose                                                                                                                                                                                                                                              |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `1FeatureExtraction.py` | Cleans and prunes raw feature files for a given temporal window. It removes high-missingness, zero-variance, near-zero-variance, and highly correlated features, then exports a cleaned CSV file.                                                    |
| `model_pipeline4.py`    | Core machine-learning pipeline. It performs Leave-One-Subject-Out cross-validation, fold-wise scaling, feature selection, model tuning, ablation testing, statistical validation, subject-level scoring, confusion matrices, and final model saving. |
| `window_analysis.py`    | Cross-window analysis pipeline. It compares model performance across different temporal windows, performs accelerometer ablation, tracks feature drift, computes Jaccard feature overlap, and generates manuscript-ready tables and figures.         |

---

## Study objective

The main objective is to evaluate whether multimodal wearable physiological signals can classify stress states accurately using shorter temporal windows.

The pipeline supports the following questions:

1. How does classification performance change across temporal windows such as 30 seconds, 1 minute, 2 minutes, 3 minutes, 4 minutes, and 5 minutes?
2. Which machine-learning models perform best under subject-independent evaluation?
3. Are early-window results driven by genuine physiological stress signatures or by accelerometer/motion artefacts?
4. Which features remain stable across LOSO folds and temporal windows?
5. How do selected features and modality importance shift across time?

---

## Dataset structure

Each input file is expected to contain one row per subject-stage segment and the following required columns:

```text
Subject
Stress Stage
<feature columns>
```

The `Stress Stage` column is expected to use the following coding:

| Code | Class            |
| ---: | ---------------- |
|  `1` | Relaxation       |
|  `2` | Physical stress  |
|  `4` | Cognitive stress |
|  `6` | Emotional stress |

The feature columns may include physiological and movement-derived features from modalities such as:

* Heart rate (`HR`)
* Electrodermal activity (`EDA`)
* Skin temperature (`Temp`)
* Oxygen saturation (`SpO2`)
* Triaxial acceleration (`Acc`)


---

## Installation

Create a clean Python environment and install the required packages.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A minimal `requirements.txt` may include:

```text
numpy>=1.24
pandas>=2.0
scipy>=1.10
scikit-learn>=1.3
statsmodels>=0.14
scikit-posthocs>=0.9
xgboost>=2.0
matplotlib>=3.7
seaborn>=0.12
joblib>=1.3
openpyxl>=3.1

# Optional, for notebooks and development
jupyter
ipykernel
black
ruff
```

---

## Step 1: Clean and prepare the feature files

The script `1FeatureExtraction.py` cleans a window-specific feature file.

It performs the following steps:

1. Loads a raw Excel feature file.
2. Prints basic dataset shape and label distribution.
3. Drops features with more than 30% missing values.
4. Removes zero-variance features.
5. Removes near-zero-variance features.
6. Removes highly correlated features using a correlation threshold of `0.95`.
7. Saves the cleaned file as a CSV.

Example:

```bash
python 1FeatureExtraction.py
```

The input file name and output file name should be updated inside the script for each temporal window.

Example input-output mapping:

```text
data_1mins.xlsx  -> clean_df_1mins.csv
data_2mins.xlsx  -> clean_df_2mins.csv
data_3mins.xlsx  -> clean_df_3mins.csv
data_4mins.xlsx  -> clean_df_4mins.csv
data_5mins.xlsx  -> clean_df_5mins.csv
```

---

## Step 2: Run the core LOSO machine-learning pipeline

The main modelling pipeline is implemented in `model_pipeline4.py`.

It performs:

* Leave-One-Subject-Out cross-validation
* Fold-wise standardisation to avoid leakage
* Variance filtering within each training fold
* `SelectKBest` feature selection within each training fold
* Group-aware inner hyperparameter tuning using `GroupKFold`
* Model evaluation using accuracy and macro-F1
* Bootstrap confidence intervals
* Friedman and Nemenyi tests across models
* Wilcoxon tests for ablation comparisons
* Subject-wise performance summaries
* Confusion matrices
* Feature-frequency and feature-importance summaries
* Final Random Forest model training and saving

Run:

```bash
python model_pipeline4.py
```

The pipeline currently supports the following models:

| Key      | Model                             |
| -------- | --------------------------------- |
| `logreg` | Logistic Regression               |
| `rf`     | Random Forest                     |
| `svm`    | RBF-kernel Support Vector Machine |
| `xgb`    | XGBoost Classifier                |

---

## Step 3: Run the cross-window analysis

The cross-window analysis is implemented in `window_analysis.py`.

It is designed around three experiments.

### E1 — Cross-window statistical comparison

Compares model performance across temporal windows using LOSO cross-validation.

Outputs include:

* Mean macro-F1 with 95% bootstrap confidence intervals
* Friedman tests across windows
* Nemenyi post-hoc comparisons
* Pairwise Wilcoxon tests against a reference window
* Holm-corrected p-values

### E2 — Accelerometer ablation

Compares the full feature set against a no-accelerometer feature set across all windows.

This helps test whether early-window performance is driven by physiological stress signatures or by motion-related artefacts.

### E3 — Feature drift analysis

Tracks how selected features change across temporal windows.

Outputs include:

* Feature-frequency drift table
* Jaccard similarity matrix between window-specific feature sets
* Modality-level feature importance shifts

Run:

```bash
python window_analysis.py
```

The window files are configured in the `WINDOW_CSVS` dictionary:

```python
WINDOW_CSVS = {
    "30secs": "clean_df_30secs.csv",
    "1min": "clean_df_1mins.csv",
    "2min": "clean_df_2mins.csv",
    "3min": "clean_df_3mins.csv",
    "4min": "clean_df_4mins.csv",
    "5min": "clean_df_5mins.csv",
}
```

---


### Ablation testing

The pipeline includes feature-set ablations such as:

* Full feature set
* No accelerometer features
* No temperature features
* HR + EDA only

These ablations help evaluate whether model performance depends on specific physiological modalities.

---

## Main outputs

After running `window_analysis.py`, the following outputs are generated under `results/`:

| Output                          | Description                                                            |
| ------------------------------- | ---------------------------------------------------------------------- |
| `window_ci_raw.csv`             | Raw cross-window model performance with mean and confidence intervals. |
| `window_comparison_table.csv`   | Manuscript-ready performance table.                                    |
| `window_stats_table.csv`        | Friedman, Wilcoxon, effect-size, and corrected p-value summary.        |
| `acc_ablation_table.csv`        | Full vs No-ACC comparison across windows and models.                   |
| `feature_drift_table.csv`       | Feature-frequency drift across temporal windows.                       |
| `jaccard_matrix.csv`            | Jaccard similarity matrix for consensus feature sets across windows.   |
| `modality_importance_shift.csv` | Modality-level importance shift across temporal windows.               |
| `results/figures/`              | Publication-ready figures at 300 dpi.                                  |

---

## Figures generated

The analysis generates several figures suitable for manuscript preparation:

| Figure                      | Description                                                             |
| --------------------------- | ----------------------------------------------------------------------- |
| `fig1_window_f1_ci.png`     | Macro-F1 across temporal windows with bootstrap confidence intervals.   |
| `fig2_acc_ablation.png`     | Full vs No-ACC feature-set comparison.                                  |
| `fig3a_jaccard_heatmap.png` | Feature-set overlap across temporal windows.                            |
| `fig3b_modality_shift.png`  | Modality-level importance shift across windows.                         |
| `supp_nemenyi_heatmaps.png` | Nemenyi post-hoc p-value heatmaps.                                      |
| `supp_delta_f1_vs_5min.png` | Early-window performance difference relative to the 5-minute reference. |

---

## Example workflow

A typical workflow is:

```bash
# 1. Clean each raw temporal-window feature file
python 1FeatureExtraction.py

# 2. Run the core LOSO model pipeline for one selected window
python model_pipeline4.py

# 3. Run the full cross-window manuscript analysis
python window_analysis.py
```

For notebook usage:

```python
from window_analysis import run_window_analysis

window_csvs = {
    "30secs": "clean_df_30secs.csv",
    "1min": "clean_df_1mins.csv",
    "2min": "clean_df_2mins.csv",
    "3min": "clean_df_3mins.csv",
    "4min": "clean_df_4mins.csv",
    "5min": "clean_df_5mins.csv",
}

results = run_window_analysis(
    window_csvs=window_csvs,
    models_of_interest=["logreg", "rf", "svm", "xgb"],
    k=10,
    tune=True,
    run_ablation=True,
    drop_relaxation=True,
    metric="f1",
)
```

---

## Reproducibility notes

* Random seeds are set for supported models such as Random Forest and XGBoost.
* The LOSO evaluation is deterministic for a fixed dataset and model configuration.
* Bootstrap confidence intervals may vary slightly unless a fixed bootstrap seed is added.
* If exact reproducibility is required, set a random seed inside all bootstrap routines.
* The current scripts use local file paths in some places. These should be changed to relative repository paths before sharing.


---

## Data availability
The raw data used for this analysis is publicly available from PhysioNet:

https://physionet.org/content/noneeg/1.0.0/

The processed feature files and cleaned CSV files are generated from the raw data as part of the analysis workflow.

---

## Citation

```text
To be updated
```

---

## Contact

For questions about the analysis pipeline, reproducibility, or manuscript-related outputs, please contact Gowtham Iyer [ gowtham DOT g DOT iyer AT gmail DOT com ]
