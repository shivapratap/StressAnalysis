# Reproducibility record

**Completed 2 November 2026:** all 232 configurations were freshly trained (4,640 outer folds). All 328 paired contrasts and 24 omnibus tests were regenerated from fresh predictions. 10814 numerical checks passed with zero failures; all 25 independent statistical checks and ten automated tests passed. The five fresh PDF figures render identically to the visually reviewed reference-derived displays. See `results/REPRODUCIBILITY_REPORT.json` and `results/generated/validation.json`.

## Scientific contract

The definitions are the supplied 14-page `mainpaperupdated.pdf` and six-page `Sup.pdf`. Both are preserved in `docs/sources/` and match the copies supplied by the author in the original project. The final revision plan, raw-data/engine audit, reviewer-response matrix, reconstruction blueprint and original frozen manifest are also preserved there. Numerical references come from the corrected Stage 2/3 ledgers and statistical CSVs, with original-to-copy hashes in `SOURCE_MANIFEST.json`.

The compact supplement's numerical values take precedence over older production drafts. `docs/DISCREPANCIES.md` records the Python version, correlation-rule wording and title differences without editing the source PDFs or changing model results.

The modelling engine is byte-identical to the corrected original. All data-dependent steps are fitted within each inner training partition: scaling, zero-variance removal, ordered upper-triangle correlation pruning, ANOVA F selection (at most ten) and the classifier. GridSearchCV selects on mean fixed-class inner-validation macro-F1 and refits the whole pipeline on the 19 outer-training participants. The outer score is the mean of the 20 fixed-class participant macro-F1 scores. Each input observation is predicted exactly once.

## Coverage

| Arm | Configurations | Coverage |
|---|---:|---|
| Principal | 144 | E1/E2 × six windows × Full/No-ACC/ACC-only × LR/RF/SVM/XGB |
| ACC-simple | 12 | E1/E2 × six windows, RF |
| Majority reference | 12 | E1/E2 × six windows, untuned most-frequent classifier |
| Restricted elementary features | 36 | E1/E2 × six windows × three sensor sets, RF |
| Joint HR/SpO2 exclusion | 12 | E1/E2 × six windows, RF |
| Physiological channel omission/standalone | 16 | E1/E2 × HR/EDA/SpO2/Temp × omitted/alone, RF, **one minute only** |
| Total | **232** | 4,640 outer folds |

The configuration enumerates the actual corrected ledger. It does not extend every sensitivity analysis to every classifier or duration. The smoke LR/ACC-simple run is deliberately outside this inventory and has a separate output path and ID.

All 328 contrasts preserve participant and observation-key alignment. Eight Holm families have sizes 4, 92, 10, 110, 36, 12, 36 and 28 (P1, S1, D1, D2, C1, R1, R2, R3). Both exact sign and exhaustive sign-flip tests are retained. The 24 O1 duration cells use tie-corrected Friedman statistics, rounded score ties at ten decimal places as in the corrected statistical script, and 99,999 participant-wise permutations. The permutation stream is reset to seed 42 per cell, with 30 chunks of 3,333; independent verification uses chunks of 999. Paired bootstrap resampling reuses one seed-0 array of 1,000 × 20 participant indices. Descriptive bootstrap uses seed-0 sampling of participant scores.

## Environment and portability

Tested Python: **3.12.5**, macOS arm64. The corrected historical model manifest uses the same version; compact Supplementary Table S7's Python 3.10 entry is inconsistent. Core package versions match that manifest. The statistical reference was computed on Linux with pandas 2.3.3; the portable implementation uses pandas 2.2.3 and is checked numerically against it. `requirements.lock.txt` records the complete newly tested environment, including reporting dependencies; it is distinct from the archived historical lock.

A new `.venv` was created inside this repository, direct requirements installed, missing LaTeX-export dependency Jinja2 added, and `pip check` passed. Installation and all run/report/verification commands use this repository's files. `results/portability_check.json` and its log record a successful smoke test from a relocated copy of source, scripts, configuration and feature data. That test shared the installed dependency interpreter but did not import original-project code or data.

`scripts/python.sh` limits numerical libraries to one thread and, on macOS, makes the local scikit-learn OpenMP runtime visible to XGBoost. Four configurations may execute independently while preserving the original two-job grouped search within each. CSV results do not depend on serialized estimator caches. Resume verifies output hashes, source/configuration identity and tested core package versions; changed or incomplete results are rejected.

## Validation artifacts

- `results/tests.xml`: ten automated tests. The original nested-fit audit checks the exact rows used by every candidate and refit. Additional adversarial tests change inner-validation labels/features and outer-test labels/features, checking unchanged corresponding fitted state, tuning and feature selection. A three-column correlation chain confirms that pruning uses **any earlier column**, even one already removed. A negative-control test changes a saved prediction and verifies nonzero failure from the numerical verifier.
- `results/reference_audit.json`: independent recomputation from **all 232 supplied reference ledgers**, full reference/input checksum validation, all 144 printed S1 means, 34 S2/S3 values, 24 S4 Emotional-class entries, S5 family results, the requested headline checks and all regenerated statistical columns. This is a supplied-reference audit, not a model rerun.
- `results/statistics_independent_verification.json`: 25 checks using saved participant scores, independently generated contrast rules, meet-in-the-middle sign-flip counting, an alternative Friedman formula/ranker and differently chunked permutations. All passed.
- `results/generated/validation.json`: verification of the **freshly trained** model inventory and fresh-ledger statistics. Its coverage flags and failure count determine whether the full reproduction passed. Do not infer full fresh coverage from the reference audit or an intentionally partial report.
- `results/generated/statistics_independent_verification.json`: second-implementation checks applied to freshly generated ledgers and statistics.
- `results/repository_checks.json`: byte-identical core engine, descriptor inventory and compact-supplement table availability.
- `results/resume_check.log`: a completed one-minute RF configuration was checked and reused after hash/identity validation.
- `results/original_preservation.json`: checksums of 15,444 pre-existing original-project files. None changed or disappeared. The two author-supplied PDFs were added by the author after the initial snapshot.
- `results/reports/`: generated tables, five data-generated figures in PDF/SVG/PNG, source CSVs and visual QA. Reference-based display generation and fresh-model-based display generation are distinguished by directory name.

Full precision uses absolute tolerance 1e-12; Friedman-statistic comparisons allow 1e-9. Printed three-decimal manuscript values allow 0.0005. Predictions, integer counts, participant keys and selected-feature/parameter records are compared exactly. Every failed numerical assertion records configuration, expected/observed value, tolerance and likely cause, and causes a nonzero exit. Missing model/statistical outputs cause failure unless `--allow-partial` is explicitly requested; missing IDs remain visible in that report.

## Scope and limitations

The six input CSVs are the historical exported features. This release can reproduce their corrected modelling and statistical analysis, but cannot establish exact regeneration from raw waveforms. No historical feature values were re-extracted or substituted. Unknown filtering, estimator parameters, onset rounding and boundary handling remain unknown. The 6.125-s record-length discrepancy is not an established onset offset; the joint-channel exclusion is not a time-shift experiment.

Protocol Figure 1 is separately maintained artwork and is copied with the official-WFDB annotation cross-check report. Table S6 source annotations are copied and identified as such; S7 is the frozen settings inventory. Classification outputs generate Figures 2–4 and S1–S2 and the model/statistical tables. No extra scientific analyses were introduced.

The 20 participants are the unit of analysis, outer fits share training data, windows share signal content, and labels are protocol conditions under a fixed order. Percentile intervals and paired tests describe this cohort/evaluation and do not account for cross-validation training overlap or between-cohort uncertainty. Non-significance and identical observed predictions do not establish equivalence. No general physiological stress detection, optimal duration, clinical utility or deployment latency is validated here.
