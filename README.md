# Observation Duration and Accelerometer Dependence in Wearable Classification of Laboratory Stress-Task Conditions

This repository examines observation duration, sensor composition and feature representation for participant-independent classification of protocol-defined laboratory stress-task conditions. It provides the corrected, fully nested analysis accompanying the revised *Scientific Reports* manuscript.

**Validation (2 November 2026):** all 232 evaluations were freshly rerun; 328 paired comparisons and 24 omnibus tests were regenerated. Full numerical verification and all ten tests passed. See [the reproducibility record](docs/REPRODUCIBILITY.md).

The outcome is task-condition classification. Protocol labels are not independently validated measurements of physiological stress. Activity and session position are confounded with condition in this fixed-order experiment; high accuracy does not establish stress-specific physiology, clinical validity, a universally optimal observation duration or real-time detection latency.

## Dataset

The [PhysioNet Non-EEG Dataset for Assessment of Neurological Status, version 1.0.0](https://physionet.org/content/noneeg/1.0.0/) contains recordings from 20 healthy adults (14 male, six female; ages 19–33). Seven recorded channels represent three acceleration axes, electrodermal activity (EDA), skin temperature (Temp), heart rate (HR), and oxygen saturation (SpO2). Acceleration, EDA and temperature were sampled at 8 Hz; HR and SpO2 at 1 Hz in a separate record.

E1 classifies first Relaxation, Physical, Cognitive and Emotional conditions (source codes 1, 2, 4, 6; 80 observations). E2 excludes Relaxation (codes 2, 4, 6; 60 observations). Every participant contributes one observation per condition at each nominal expanding onset window: 30 s, 1, 2, 3, 4 and 5 min. Longer windows contain the shorter ones; the number of independent participants remains 20.

The repository includes the **six original 245-feature CSV tables used in the corrected analysis**, their checksums, and portable reference prediction ledgers. No raw waveform download is required to run the models. Obtain raw waveforms, headers and annotations separately from PhysioNet if investigating the source recordings. No exact historical raw-to-feature generator is available: resampling, filtering, artefact handling, complex-estimator parameters, fractional onset rounding and boundary handling were not recovered. The scripts deliberately do not re-extract historical features. See [data/README.md](data/README.md).

Dataset citation: Birjandtalab J, Cogan D, Pouyan MB, Nourani M. *A Non-EEG Biosignals Dataset for Assessment and Visualization of Neurological Status*. IEEE SiPS, 2016, pp. 110–114. [doi:10.1109/SiPS.2016.27](https://doi.org/10.1109/SiPS.2016.27). Dataset [doi:10.13026/C26Q2Z](https://doi.org/10.13026/C26Q2Z). The manuscript also cites Goldberger et al., *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation 101:e215–e220 (2000).

## Repository organization

```text
.
├── README.md
├── requirements.txt            # pinned direct dependencies
├── requirements.lock.txt       # complete tested environment
├── configs/revised_analysis.yaml
├── data/
│   ├── README.md
│   └── features/               # six unchanged input CSVs
├── src/
│   ├── core_pipeline.py        # corrected nested engine, preserved unchanged
│   ├── experiments.py          # checks inputs, runs models, exports audit ledgers
│   ├── statistics.py           # exact paired tests and duration permutations
│   ├── figures.py              # invokes adapted manuscript plotting scripts
│   ├── tables.py               # reconstructs metrics and compact-supplement tables
│   └── display/                # corrected plotting sources and shared loader
├── scripts/
│   ├── python.sh               # local venv, one numerical thread, macOS OpenMP
│   ├── run_all.py              # full inventory, filters, smoke test and resume
│   ├── report.py               # statistics / tables / figures command
│   ├── verify_results.py       # independent numerical verification, JSON report
│   └── verify_statistics.py    # second implementation of statistical checks
├── tests/                     # nested-fit, adversarial leakage, schema and verifier tests
├── results/
│   ├── reference/              # supplied corrected results; never training output
│   ├── generated/              # fresh model outputs (ignored by Git)
│   ├── reports/                # generated tables, plots and figure source data
│   └── *.json                  # machine-readable validation records
├── docs/
│   ├── REPRODUCIBILITY.md
│   ├── DISCREPANCIES.md
│   ├── SOURCE_MANIFEST.json    # original-to-copy mapping and SHA-256
│   ├── ADAPTATIONS.md
│   ├── sources/               # supplied PDFs and scientific specifications
│   ├── upstream/              # only relevant original source snapshots
│   └── artwork/               # separately maintained protocol Figure 1
└── .gitignore
```

The `.yaml` configuration uses JSON syntax, a YAML 1.2 subset read with Python's standard `json` parser. It contains all ordered feature names, exact feature subsets, participant splits, 232 configurations, hyperparameter grids, estimator settings and 328 oriented contrasts. No paths into another checkout are needed at runtime.

## Installation

Tested on macOS arm64 with **Python 3.12.5**, NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, XGBoost 3.0.2 and joblib 1.5.1. Matplotlib 3.10.7 generates plots; Jinja2 supports LaTeX table export. The tested complete environment is pinned in `requirements.lock.txt`.

From this repository root:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
sh scripts/python.sh -m pip check
sh scripts/python.sh -m pytest -q
```

`python3.12` must select Python 3.12.5 to match the tested interpreter. `scripts/python.sh` uses only this repository's `.venv`, sets numerical libraries to one thread, and on macOS exposes scikit-learn's bundled OpenMP library to XGBoost. On Linux the environment may require the system OpenMP runtime (`libgomp`). Cross-platform numerical agreement must be assessed with the verifier, not assumed.

The provided supplement's Python 3.10 entry conflicts with the corrected run manifest's Python 3.12.5. The main manuscript's “earlier retained column” correlation wording also differs from the corrected upper-triangle rule. Both are documented in [docs/DISCREPANCIES.md](docs/DISCREPANCIES.md); scientific outputs are not adjusted to conceal them.

## Running the experiments

Run every command below from the repository root. Training reads `data/features/` and writes only under the chosen `results/` directory. Outputs are separate from immutable supplied references.

1. **Small smoke test**: a fast, fully nested 20-participant LR run with six ACC-simple columns. It tests the real input/runner/export path but is outside the manuscript inventory.

   ```sh
   sh scripts/python.sh scripts/run_all.py --smoke --output results/smoke
   ```

2. **One-minute Full Random Forest**, E1 and E2, using the complete published grid and 20 outer folds:

   ```sh
   sh scripts/python.sh scripts/run_all.py --arm main --window 1min --model rf --feature-group Full --output results/generated
   ```

   Add `--experiment E1` or `--experiment E2` for one experiment. `--feature-group No-ACC` and `--feature-group ACC-only` select the corresponding principal representations. Use `--list` to inspect any filtered inventory without fitting.

3. **Complete revised analysis**: all 232 evaluations, including 12 majority references. Four independent configurations can run concurrently; each uses the same two-job inner search.

   ```sh
   sh scripts/python.sh scripts/run_all.py --workers 4 --output results/generated
   ```

   Use `--workers 1` for sequential execution or limited memory. This is a substantial nested computation: 4,640 outer folds and many inner fits. The runner verifies completed output hashes and configuration/runtime identity before resuming. A failed or incompatible configuration raises an error; choose a new output directory after changing code or dependencies. It never borrows results from `results/reference/`.

4. **Statistical comparisons** from the full set of fresh prediction ledgers:

   ```sh
   sh scripts/python.sh scripts/report.py statistics --input results/generated
   sh scripts/python.sh scripts/verify_statistics.py results/generated results/generated/statistics results/generated/statistics_independent_verification.json
   ```

5. **Manuscript tables and figures** from the saved results:

   ```sh
   sh scripts/python.sh scripts/report.py tables --input results/generated --output results/reports/generated/tables
   sh scripts/python.sh scripts/report.py figures --input results/generated --output results/reports/generated/figures
   ```

   These produce Figures 2–4 and S1–S2 (PDF/SVG/PNG), Table 1, compact Supplementary Tables S1–S5 as machine-readable tables, and their underlying data. Figures require all 232 configurations and the statistical CSVs. Protocol Figure 1 and annotation-derived Table S6 are separately maintained source/audit assets; model settings in S7 are represented by the frozen configuration, not estimated from predictions.

6. **Numerical verification** against every supplied corrected configuration and statistical result:

   ```sh
   sh scripts/python.sh scripts/verify_results.py --input results/generated --report results/generated/validation.json
   ```

   This command fails on missing configurations, prediction differences, score or interval differences, missing statistics, or values outside explicit tolerances. For a deliberately partial training run, append `--allow-partial`; the report retains the missing-configuration list and does not claim complete coverage. The smoke run has its own identifier and is not a manuscript reproduction.

To regenerate displays and statistics quickly **from supplied reference ledgers**, without model training:

```sh
sh scripts/python.sh scripts/report.py statistics --input results/reference --output results/recomputed_statistics
sh scripts/python.sh scripts/verify_statistics.py results/reference results/recomputed_statistics results/statistics_independent_verification.json
sh scripts/python.sh scripts/verify_results.py --input results/reference --audit-reference --statistics-dir results/recomputed_statistics --report results/reference_audit.json
sh scripts/python.sh scripts/report.py tables --input results/reference --output results/reports/reference/tables
sh scripts/python.sh scripts/report.py figures --input results/reference --output results/reports/reference/figures
```

`--audit-reference` is explicit because auditing supplied predictions is distinct from rerunning the classifiers.

## Understanding the outputs

Each `results/<run>/evaluations/<configuration_id>/` contains portable CSVs. IDs identify arm, experiment, window, feature group and classifier. `predictions.csv` preserves participant, source row, true/predicted stage, outer fold, selected features and best parameters. `subject_scores.csv` contains fixed-class macro-F1, accuracy, errors and support for each participant. `summary.csv` contains participant means, standard deviations, ranges, percentile bootstrap intervals, pooled diagnostic F1 and error summaries.

`selected_features.csv`, `inner_selected_features.csv`, inner/outer membership files, candidate tuning scores, best parameters and model feature importances document the fitting path. Inner feature records are explicitly labelled training-only reconstructions, additional to the actual candidate fits. `run.json` records configuration, software/source identity, completion status and hashes; `warnings.json` preserves modelling warnings. No pickled model is needed to inspect or verify results.

For a participant, macro-F1 is the arithmetic mean of per-class F1 over the fixed experiment class set; undefined class F1 is zero. The reported primary measure is the arithmetic mean of these 20 participant macro-F1 scores. It differs from pooled macro-F1 over all 80 or 60 observations.

| Representation | Candidate columns | Channels / descriptors |
|---|---:|---|
| Full | 245 | All seven channels, 35 descriptors each |
| No-ACC | 140 | EDA, Temp, HR, SpO2 |
| ACC-only | 105 | Three acceleration axes |
| Restricted Full / No-ACC / ACC-only | 28 / 16 / 12 | Mean, median, SD, mean absolute value per included channel |
| ACC-simple | 6 | SD and mean absolute value per acceleration axis |
| No-HR-SpO2 | 175 | Joint omission, RF at every duration |
| Individual omission / standalone | 210 / 35 | HR, EDA, SpO2, Temp, RF at one minute only |

These are candidate counts before training-fold variance/correlation removal and ANOVA selection of at most ten. Duplicate elementary descriptors can reduce distinct column counts further.

Statistics outputs contain all 328 paired comparisons, with A-minus-B orientation, aligned participant mean/median differences, paired bootstrap intervals, positive/negative/tied counts, both exact tests and both Holm adjustments. The eight families have sizes P1=4, S1=92, D1=10, D2=110, C1=36, R1=12, R2=36, R3=28. Omnibus O1 contains 24 tie-corrected Friedman-statistic tests with 99,999 participant-wise permutations and a separate Holm adjustment. Bootstrap resamples=1,000, bootstrap seed=0, model/permutation seed=42; ties use absolute tolerance 1e-12. Nonsignificance does not establish equivalence.

## Reproducing the manuscript results

The full verifier checks exact participant alignment and predictions, participant scores, aggregate means/intervals/errors, selected features and tuning parameters, every available numerical statistical column, and all 144 printed Table S1 means. It also checks the one-minute RF headline values below, both Full-minus-No-ACC effects (0.231 E1, 0.328 E2), all four E2 Full/ACC-only prediction agreements, one-minute Full RF error totals (1 and 2), and the three-minute E2 RF Cognitive→Emotional / Emotional→Cognitive counts (11 / 5).

| One-minute RF | E1 | E2 |
|---|---:|---:|
| Full | 0.983 | 0.956 |
| ACC-only | 0.917 | 0.956 |
| No-ACC | 0.752 | 0.628 |
| Restricted Full | 0.983 | 0.978 |
| ACC-simple | 0.850 | 0.978 |

These values are verification assertions, never generated model outputs. Full-precision comparisons use absolute tolerance 1e-12 (Friedman statistics 1e-9); printed three-decimal values allow 0.0005. Failures report configuration, metric, expected and observed values, tolerance and likely source in JSON, and the process exits nonzero.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for tested execution, full coverage and validation status, and [docs/DISCREPANCIES.md](docs/DISCREPANCIES.md) for source inconsistencies and extraction limits. This small fixed-order cohort and shared outer-training sets limit uncertainty estimates and generalisation; no new physiological stress labels, timing-shift experiment or external validation are claimed.

## Provenance and licensing

[docs/SOURCE_MANIFEST.json](docs/SOURCE_MANIFEST.json) maps copied source files and input/reference tables to original SHA-256 values. [docs/ADAPTATIONS.md](docs/ADAPTATIONS.md) explains the changes to the corrected runner, statistics and plotting code. `docs/upstream/` preserves necessary source snapshots; historical notebooks, caches, legacy models and unrelated feature datasets are excluded.

No reusable code license was found and the author has not selected one, so no `LICENSE` file is invented. The first author must select code licensing terms before public release. PhysioNet distributes the source dataset under the Open Data Commons Attribution License v1.0; dataset attribution and terms remain applicable independently of future code licensing. The folder is prepared for author review; no Git repository, remote or publication was changed.
