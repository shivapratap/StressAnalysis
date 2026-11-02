# Figure 1 — annotation verification and discrepancy report (separate from the figure)

## 1. Official-reader verification

| Item | Result |
|---|---|
| Reader | Official `wfdb-python` (MIT-LCP), source commit `7a6a7e1ce93b5cb4a1df8783dfebda6b3331ba16` (4.3.1 line), functions `wfdb.rdann` and `wfdb.rdheader`. PyPI was not reachable from this environment, so the package was imported from the GitHub source tree (dependency `fsspec` also from source; `soundfile`, unused for annotations, stubbed). `wfdb.__version__` therefore reports "unknown". |
| Files read | 20 × `SubjectN_AccTempEDA.atr` and `.hea` from `Raw Data/physionet-noneeg`. SHA-256 of all 40 files matched the dataset `SHA256SUMS.txt` (40/40). No waveform samples were read. |
| Annotation count / sampling frequency | 8 per participant (160 total); fs = 8 Hz; annotation symbol `"` only; no subtype, channel or num fields set |
| Sample indices, 160 annotations | **identical** to the custom decoder (`raw_annotations_decoded.csv`) |
| Labels (`aux_note`), 160 annotations | **identical** (`Relax, PhysicalStress, Relax, EmotionalStress, CognitiveStress, Relax, EmotionalStress, Relax` for all 20) |
| Derived stage onset, end and duration (160 segments; last stage ends at header `sig_len`/8) | **identical** to `raw_stage_segments.csv`; max absolute difference 0.0 s |
| Outputs | `validation/fig1_wfdb_crosscheck_by_subject.csv`, `fig1_wfdb_derived_segments.csv`, `fig1_wfdb_discrepancies.json` (empty list), script `scripts/10_fig1_wfdb_crosscheck.py` |

**Conclusion:** no discrepancy between the custom decoder and the official reader. The open item in the previous Figure 1 status is closed. Figure 1 timings now read from the official-reader output.

## 2. Annotation-related discrepancies and ambiguities (none involve the decoder)

| # | Finding | Evidence | Handling in Figure 1 |
|---|---|---|---|
| 1 | **Annotated durations exceed documented nominal durations** for two analysed stages. Physical: documented 5 min (1+2+2), annotated median 326 s (324–328). Cognitive: documented 5 min (3+2), annotated median 354 s (346–364), with the 40-s instruction segment annotated separately. Relaxation 300 s and Emotional ≈ 360 s (1 min anticipation + film) agree (annotated median 359 s). | `fig1_wfdb_derived_segments.csv`; documentation text | Sub-phase boundaries are placed at nominal 60/180 s (Physical), 180 s (Cognitive), 60 s (Emotional) from annotated onset and labelled approximate. The extra 26 s / 54 s are unexplained; actual transition times may differ. |
| 2 | **Relaxation (first stage) is 298 s in participants 12 and 20**, so a nominal 300-s interval extends 2 s beyond the annotated stage into the next. | derived segments | Intervals labelled nominal; stated in caption. |
| 3 | **Emotional stage 6 lasts 610.125 s (participant 11) and 601.125 s (participant 20)**, versus 355–359 s for the others; no explanation in source. | derived segments | Range shown beneath the bar; first 300 s analysed regardless. |
| 4 | **Labels do not identify stage role.** Both the 40-s mini-emotional segment and the Emotional stage carry `EmotionalStress`; four stages carry `Relax`; no sub-phase markers exist. The `(1)…(7)`/`(3b)` numbering used in this project is positional (documentation numbers 7 stages; the annotation file has 8 segments because documented stage 4 is split into mini-emotional + cognitive). | `raw_annotations_decoded.csv`, official `aux_note` | Role assigned by position; Rest stages and the 40-s segment drawn as not analysed. |
| 5 | **Onset convention.** First annotation is at sample 1 (0.125 s at 8 Hz); onset time is taken as sample/fs. A ≤ 1-sample (0.125 s) convention uncertainty exists. | official reader | Negligible at figure scale; not drawn. |
| 6 | **Inter-device length difference of 6.125 s** between the 8-Hz (ACC/Temp/EDA) and 1-Hz (HR/SpO₂) records for every participant; location and cause unknown, so common onset for the HR/SpO₂ channels is an assumption. | `raw_record_lengths.csv` | Stated in caption; not depicted as an onset shift. |
| 7 | **Documentation source.** Sub-phase durations were read from the archived PhysioNet page (`archive.physionet.org/physiobank/database/noneeg`). The current `physionet.org/content/noneeg/1.0.0/` page could not be fetched in this session (not on the fetch allowlist), so wording on the current page is unconfirmed. | — | Quote and URL recorded in `data/figure1_subphase_documentation.csv`. |
| 8 | **Change from Figure 1 v1.** v1 drew Cognitive and Emotional as single undivided bars because their sub-phase durations had not been checked; the documentation does give them (counting 3 min then Stroop 2 min; 1 min anticipation then film). The "film onset not annotated" and "transition time not annotated" statements remain true: boundaries are documented durations, not annotated events. | — | Boundaries drawn dashed and labelled approximate. |

## 3. Documented nominal phases used (verbatim source phrases in `data/figure1_subphase_documentation.csv`)
Physical: stand 1 min → 1 mph 2 min → 3 mph 2 min. Cognitive: count backwards by sevens from 2485, 3 min → Stroop test, 2 min (instructions read during the preceding 40-s mini-emotional segment). Emotional: told a five-minute horror-film clip would start in one minute → film (*The Horde*). Relaxation: five minutes.

## 4. Not done / limits
No waveform was inspected, so no phase transition was verified from signals. The documentation describes nominal protocol durations, not what each participant did.
