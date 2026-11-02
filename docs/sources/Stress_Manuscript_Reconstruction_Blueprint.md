# Scientific Reports Major Revision — Manuscript Reconstruction Blueprint

**Project:** Gowtham's stress-task wearable classification paper  
**Prepared:** 1 November 2026  
**Status:** Stage 2/3 scientific and narrative blueprint; not a rewritten manuscript or a certification of independent raw-data reproduction  
**Submitted title:** *Temporal Sufficiency of Multimodal Wearable Signals for Classifying Task-Induced Stress States*  
**Recommended working title:** *Accelerometer Dependence and Observation Duration in Wearable Classification of Laboratory Stress-Task Conditions*  
**Author gate:** Editorial direction accepted in conversation. Exact central-claim and title wording, priority of E2, and the Figure 1 design should be explicitly signed off by the corresponding author before LaTeX rewriting.

## 0. Decision and evidence hierarchy

**Decision: PROCEED WITH DECLARED LIMITS to manuscript architecture; HOLD FOR AUTHOR SIGN-OFF before the full manuscript rewrite.** No additional modelling experiment is needed for the central contribution. The outstanding tasks are bounded annotation/source verification, literature integration, publication-ready plots and manuscript production.

**Evidence priority:** (1) verified corrected Stage 2/3 prediction and metric CSVs and frozen statistical outputs; (2) source protocol documentation and corrected methods provenance; (3) historical submitted LaTeX/PDF for original factual descriptions, subject to documented correction; (4) literature verified at primary source. The handoff's `final_audit` stage-phenotype and temperature screens are **descriptive and not independently verified**. Do not promote them to a waveform-based diagnosis or causal finding.

**Sources used:** `handoff/00_HANDOFF_README.md`, `01_ANALYSIS_STATUS_AND_RESULTS.md`, `02_CLAIM_TO_EVIDENCE_MATRIX.md`, `03_FIGURE_AND_TABLE_INVENTORY.md`, `04_METHODS_AND_PROVENANCE.md`, `05_REVIEWER_CLOSURE_MATRIX.md`, `07_UNRESOLVED_DECISIONS.md`, Stage 2/3 result CSVs, `statistics/contrast_results.csv`, the submitted `Manuscript.tex`, reviewer source files, `STRESS_PAPER_FINAL_REVISION_PLAN.md`, and the manuscript playbook. Public literature/source verification links appear in §12.

**Readiness:** Core numerical results are ready. The handoff records 144/144 corrected primary-grid configurations, 12 ACC-simple RF configurations, 36 restricted-feature RF configurations, 12 HR+SpO₂ exclusions and 16 focused modality checks completed/verified, alongside corrected statistics and participant-level ledgers. This is **verified within Cowork's reported execution and reconstruction checks**, not a claim that the present editorial pass reran the models. A raw annotation decoder cross-check with official WFDB remains open.

---

## 1. Approved scientific positioning: one question, three contributions

### 1.1 The central scientific issue

Earlier work has shown that wearable signals can discriminate laboratory-labelled stress tasks, sometimes over short observation windows. Such performance does not uniquely identify physiological stress: recorded activity, posture, anticipation, task identity and protocol order may be predictive. The methodological question here is **how observation duration and sensor composition jointly shape that discrimination** in a fixed-order protocol, and whether the conclusion survives a simpler feature representation.

**Recommended central-claim sentence for the manuscript (proposed wording):**

> In a fixed-order laboratory protocol, early participant-independent discrimination of labelled stress-task conditions showed substantial dependence on accelerometer-derived information, while the duration–performance pattern varied across sensor representations and remained broadly evident when complex descriptors were excluded.

**Plain-language meaning:** The classifier is very good at telling which laboratory task was performed after observing about a minute, but much of that ability is associated with acceleration measurements. The study does not show that a device detects psychological stress in daily life after one minute.

### 1.2 Three supported contributions in priority order

| Priority | Contribution | Core support | Boundary |
|---|---|---|---|
| **C1: Primary** | Quantification of ACC predictive dependence | At 1 min, RF Full minus No-ACC participant-mean macro-F1: **+0.2312** in E1, 95% bootstrap CI [0.1375, 0.3438], Holm exact sign p=0.0029; **+0.3278** in E2, [0.2222, 0.4500], p=0.0005 | Predictive dependence, not causal effect of movement, and not a direct test of stress specificity |
| **C2: Secondary** | Duration–performance profiles depend on sensor representation | Full and ACC-only show the highest observed mean at 1 min for all four classifiers in E1/E2 (E2 LR ties at 2 min); 1 versus 2 min not distinguished; exploratory duration tests detect variation in 16/16 ACC-containing cells and 0/8 No-ACC cells | Nested prefixes sample changing task subphases; differences in significance are not themselves a formal interaction test |
| **C3: Robustness** | The 1-min pattern is not wholly reliant on complex descriptors | Restricted elementary-feature RF Full: **0.983 E1**, **0.978 E2** at 1 min; original Full: **0.983 E1**, **0.956 E2**; none of 36 restricted-versus-original comparisons survives Holm | Not equivalence; historical preprocessing and exact numerical definitions of all descriptors have not been reconstructed |

**Ancillary result:** E2 one-minute Full and ACC-only yield *identical held-out predictions on all 60 rows for each of the four classifiers*. This is empirical agreement on this dataset, not proof that physiological channels have zero incremental value elsewhere. E1 has an unresolved +0.0667 RF difference (four positive participant differences, raw exact p=0.125, Holm p=0.25), potentially involving the first Relaxation temperature pattern.

### 1.3 What the work must not claim

No: physiological stress-state detection as an independently validated construct; movement *causes* the scores; ACC is *only* motion artifact; non-ACC channels are physiologically uninformative; removal of acceleration controls all activity effects; E2 is a natural experiment; one minute is the uniquely optimal, universally sufficient or prospectively deployable interval; a reduction of analysed data from five to one minute is an experimentally demonstrated reduction in detection latency/energy; non-significant differences establish equivalence; historical feature estimators are validated by a restricted-feature sensitivity; 6.125 s of difference in record length establishes an onset shift; or study-specific feature provenance was recovered when it was not.

### 1.4 The strongest sceptical-reviewer challenge

**Challenge:** “Is this merely a restatement that physical task labels are easy to recognize from accelerometers, with limited novelty and no validated stress ground truth?”

**Response the paper must earn through its evidence, not rhetoric:** The substantive contribution is not ACC dominance alone. It is the *quantified duration-by-representation characterization across all six onset-anchored periods*, using participant-grouped fully nested evaluation, ACC-only and No-ACC conditions, restricted features, uncertainty and class/participant errors. The work offers evidence about interpreting an early-window benchmark, while making clear that it is **not** an activity-matched experiment and cannot isolate stress from protocol context. Explicitly compare with prior active-exercise challenge studies and studies showing genuine stress-linked movement changes (§12).

---

## 2. Proposed title, reader pitch and controlled vocabulary

**Preferred title (12 words):** *Accelerometer Dependence and Observation Duration in Wearable Classification of Laboratory Stress-Task Conditions*.

**Alternative (more explicit about protocol):** *Observation Duration and Accelerometer Dependence in Classification of Fixed-Order Laboratory Stress-Task Conditions*.

Keep “stress-task conditions” rather than “stress states”; “classification” rather than “detection”; avoid “temporal sufficiency” in title. The primary title is less cumbersome; reserve fixed order for Introduction, Figure 1, Methods and limitations.

**Three-sentence pitch:** (1) Wearable classifiers are evaluated on protocol-defined stress tasks using short physiological observation windows, but early accuracy is not necessarily stress-specific. (2) In a fixed-order dataset, window extension also changes the represented task behaviour, and accelerometers can carry direct task-context information. (3) Across two classification settings, six durations and corrected participant-independent analyses, ACC inclusion explains substantial performance differences and changes how the early-window finding should be interpreted.

| Prefer | Avoid or qualify |
|---|---|
| `labelled laboratory stress-task conditions`, `protocol-defined classes` | `validated stress states`, unqualified `stress detection` |
| `onset-anchored expanding observation window` | `real-time detection time`, `latency reduction` |
| `highest observed mean`, `candidate early operating point` | `optimal window`, `temporal sufficiency` |
| `predictive dependence on accelerometer-derived information` | `movement caused the classification`, `controlled for activity` |
| `identical held-out predictions under E2` | `statistical equivalence`, `no incremental physiological value` |
| `restricted-feature sensitivity` | `validated entropy/fractal estimators` |
| `record-duration discrepancy of unknown location` | `known 6.125-s sensor offset` |
| `exploratory/revision-planned comparison` | `preregistered hypothesis` or `confirmatory discovery` |

---

## 3. Four research questions and inferential specification

**RQ1 — Duration.** How does participant-independent classification of protocol conditions vary across the first 30 s, 1, 2, 3, 4 and 5 min? Report E1/E2 and all four classifiers. No prespecified physiological “sufficiency threshold” or clinical latency target exists.

**RQ2 — Sensor composition.** How does the performance and duration profile differ among Full, No-ACC and ACC-only inputs, and what is the one-minute paired RF Full-minus-No-ACC contrast? E1 and E2 reported separately.

**RQ3 — Representation.** Are the key patterns preserved using elementary descriptors and a six-feature ACC-simple representation? This tests dependence on the candidate feature family, not validity of upstream feature extraction.

**RQ4 — Error structure and other modalities.** How consistent are the results across participants/classes, and what is retained in HR, EDA, SpO₂ and temperature alone or with individual channels removed?

**Hypothesis wording policy (Reviewer 2 I5):** These are exploratory questions from an originally exploratory observational analysis. The primary RF one-minute ablation contrast and remaining comparison families were **revision-planned after initial-result/reviewer awareness**, not independently preregistered. Do not invent directional historical hypotheses. A suitable sentence in the Introduction is: “We evaluated four exploratory questions concerning observation duration, sensor composition, representation sensitivity and participant-level error structure; the principal paired contrasts were specified for the revision and interpreted with this post-review context in mind.” If the authors have a documented earlier directional hypothesis, add it with provenance; otherwise do not fabricate one.

**Primary estimand:** equally weighted **participant mean of fixed-class macro-F1** (20 participant scores), not a pooled-observation macro-F1. Binary chance baselines are not relevant: E1 4-class majority Dummy macro-F1 0.100; E2 3-class 0.167. One labelled observation per participant per class per window (80 E1 / 60 E2). Use `n=20 participants` and counts to prevent an illusion of 80 independent participants.

**Inference:** Exact paired sign tests as the primary specified comparison where appropriate, zero differences excluded; exact sign-flip as sensitivity; participant bootstrap mean-difference CIs; Holm corrections within *explicitly stated* families. Report positive/negative/zero difference counts (P1: E1 Full−No-ACC 11/0/9, E2 14/0/6). Eight comparison families and 328 contrasts exist in the frozen revision report; do not promote unplanned secondary comparisons to independent confirmatory evidence. The 24-cell exploratory O1 duration test belongs mainly in the supplement, with a cautious main-text summary if used. Overlapping LOSO training sets and n=20 limit inferential independence and power.

---

## 4. Recommended paper structure and paragraph-level architecture

**Article structure:** Title → unstructured abstract → Introduction → Results → Discussion → Methods → references/declarations/legends. This matches the current *Scientific Reports* recommended structure, although the journal does not mandate the section order. There should be **no independent long “Background” survey** and generally no detailed subheadings inside the Discussion. A brief concluding paragraph within the Discussion is preferable to a repetitive extended Conclusion; retain a very short separate Conclusion only if useful for reviewer response or journal consistency.

**Target length:** Abstract 160–190 words (hard maximum 200). Introduction ~650–850 words, Results ~1,100–1,500, Discussion ~900–1,200, separate Conclusion 80–110 if retained; Methods as needed for reproducibility (typically ~1,500–2,300 plus supplement). Suggested main text under approximately 4,500 words excluding Abstract/Methods/References/legends; these are planning targets, not exact requirements. No more than eight main figures/tables under current journal guidance; aim for **four figures and one principal table** unless the eventual layout demands a sixth display.

### 4.1 Abstract — write last

Structure within one **unheaded** paragraph:

1. **Problem (1–2 sentences):** strong task-labelled wearable classification does not establish stress specificity; short windows and task behaviour are intertwined.
2. **Methods (2 sentences):** retrospective PhysioNet Non-EEG study of 20 participants; six onset-anchored durations; E1/E2; fully nested participant-held-out comparison across sensor sets; restricted-feature sensitivity.
3. **Key findings (2–3 sentences):** report E1/E2 primary RF Full-versus-No-ACC effect sizes, their CI and optionally exact multiplicity-adjusted p; E2 agreement Full/ACC-only; note one-minute high observed performance but no unique optimality/equivalence; feature robustness.
4. **Interpretation (1–2 sentences):** the high scores quantify protocol-condition discrimination with pronounced ACC dependence; no validated stress response or universal short duration.

**Provisional abstract content anchor — not a submission-ready Abstract:** “We retrospectively investigated how observation duration and sensor composition influence the classification of labelled laboratory stress-task conditions from wearable recordings in 20 participants. Six expanding windows, from 30 s to 5 min, were evaluated in four- and three-class settings using fully nested participant-held-out learning and complementary sensor/feature ablations. At one minute, Random Forest participant-mean macro-F1 decreased from 0.983 to 0.752 after excluding acceleration in the four-class task and from 0.956 to 0.628 in the three-class task. One-minute Full and ACC-only predictions agreed on all 60 held-out three-class observations. Performance trends varied across sensor representations; one and two minutes were not statistically distinguished. The principal pattern persisted in models restricted to elementary descriptors. These results characterize task-condition discriminability and its dependence on accelerometry, without establishing physiological stress specificity or universal one-minute sufficiency.” This is a **content scaffold only**; finalize after figure and results verification, and avoid overloading with all statistics.

### 4.2 Introduction — four paragraphs, no literature catalog

**P1 — Measurement construct (why this matters).** Wearables sense autonomic and behavioural correlates, but stress is a latent construct, not interchangeable with protocol labels. Differentiate stimulus/task identity, arousal, subjective stress and stress detection. Use Pinge (2024), Sharma et al. (2026) and, where useful, Shiotani et al. (2025). Transition: observation-window performance must be interpreted in light of what was labelled.

**P2 — Early-window literature and limitation.** Short windows (30–120 s) and multimodal classification already have precedents; do not claim invention or set up a strawman that all prior studies used five-minute epochs. Cite Chouhan (2026), Yang et al. (2025), Sajid et al. (2026), the 2025 window-size study and optional 2026 SmartComp comparison. Clarify that overlapping or expanding windows estimate classification from retrospectively known task onset, not prospective time-to-detection. Transition: more signal duration may change the task content, not just sample size.

**P3 — Confounding and interpretation.** Discuss (i) exercise-related false-stress responses under an active challenge (Aydoğan & Villagra Povina 2026), (ii) task-order effects (Gutierrez Maestro et al. 2023, *Stress Lingers*), and (iii) **genuine stress-linked changes in movement** under randomized psychosocial stress/control conditions (Richer et al. 2024). These are complementary, not contradictory: acceleration may carry behavioural response and protocol identity. **Neither existing exercise-confound work nor task-order work is novel here.**

**P4 — Gap, dataset and RQs.** Acknowledge studies on the same Non-EEG dataset, including Kaya (2019), prior authors' work and Ladakis et al. (2025), to prevent “first analysis of this data” overclaim. Define the specific unaddressed characterization: across six nested durations, how does performance depend on acceleration inclusion and simplified features with fully nested grouped validation? State E1/E2 and the four exploratory RQs. Avoid a claim that no paper has ever examined the combination unless independently substantiated.

**Transition to Results:** “We first describe the corrected duration profiles, then assess the contribution of acceleration, the sensitivity to feature representation and the participant-level errors underlying the aggregate scores.” This can appear at the end of the Introduction or opening Results, not both.

### 4.3 Results — five connected scientific questions

**Opening / Results 1 — What the corrected models can classify (roughly 150–220 words).**
- Define performance as participant-mean macro-F1 and class sets without re-explaining the entire Methods.
- Report one-minute Full across models in compact prose: E1 LR 0.967, RF 0.983, SVM 0.950, XGB 0.967; E2 LR/SVM 0.933, RF/XGB 0.956.
- Report that **28 of 40 non-one-minute Full-model cells changed** after fully nesting selection, and figures/tables use only corrected outputs. The historical-method correction is a simple Methods statement; avoid an audit-style paragraph in Results.
- State the analytic difference between E1 and E2 without calling E2 independent, randomized or activity controlled. Avoid presenting perfect near-one-minute performance as stress specificity.
- Source: `figure_data/stage2_reconstruction/reconstructed_metrics_all_configs.csv`; `submitted_vs_revised_full_sensor.csv`.

**Results 2 — Does accelerometer inclusion change the duration–performance profile? (about 300–400 words; core finding).**
- **Figure 2**: six-duration RF profiles of Full, ACC-only and No-ACC, in E1 and E2, with participant CIs; secondary classifier profiles in supplement.
- **Table 1**: one-minute paired RF P1 effects with 20-participant CI, positive/negative/tied counts, Holm sign p.
- Report E1 0.983 vs No-ACC 0.752, +0.231 [0.138, 0.344], Holm p=0.0029; E2 0.956 vs 0.628, +0.328 [0.222,0.450], Holm p=0.0005.
- Report ACC-only RF E1 0.917 and E2 0.956; E2 Full and ACC-only agree across 60/60 observations (all four classifiers), E1 Full−ACC-only +0.067 [0.017,0.133] but 4 nonzero participants, raw p=0.125, Holm p=0.25. **Do not call E1 gain significant or E2 equivalent.**
- One-minute Full/ACC-only mean is the observed maximum across classifiers and both tasks, **with E2 LR 1-min/2-min tie**. No 1-versus-2-minute superiority; no unique optimal window. No-ACC mean maxima are model-specific (E1 LR/SVM 2 min, E1 XGB 5 min, E2 RF 4 min).
- Exploratory O1: all 16 ACC-containing model/experiment duration series show adjusted significance, none of eight No-ACC series; caveat that a direct interaction has not been estimated.
- Connect the descriptive duration profiles to documented changing task phases, **without asserting those phase changes caused the curves**. Source: `peak_window_by_cell.csv`, `omnibus_O1_results.csv`, `statistics/contrast_results.csv`.

**Results 3 — Does the result survive simplifying feature representation? (about 170–240 words).**
- **Figure 3**: show one-minute original versus restricted Full/No-ACC/ACC-only for E1 and E2, optionally a compact panel showing duration-wise original-minus-restricted effects. The 12 ACC-simple results appear in the same display or a supplement subpanel, but avoid illegible six-way curves.
- Restricted elementary set: mean, median, SD and MAV per channel; Full 28 columns, No-ACC 16, ACC-only 12. One-minute restricted Full RF 0.983 (E1), 0.978 (E2), restricted No-ACC 0.725/0.633 and restricted ACC-only 0.867/0.978. ACC-simple six descriptors 0.850/0.978.
- Report **no Holm-significant original-versus-restricted differences in 36 comparisons**, but do not infer equivalence. Mention 30-s restricted E1 Full (0.779) exceeds original (0.625) descriptively, reinforcing that complex short-window descriptors should not be assumed reliable. Avoid implying validated SampEn/entropy estimates.
- Feature audit (constant/near-constant feature columns) is in supplement. Source: Stage 3 summary CSVs, statistical R1/R2 families.

**Results 4 — What information remains in non-ACC modalities? (about 100–160 words).**
- At one minute, excluding HR, EDA or SpO₂ individually leaves RF Full unchanged in both experiments. Joint HR+SpO₂ exclusion leaves the main RF pattern unchanged at 30 s–3 min. E1 exclusion of temperature reduces Full RF to ~0.917; however the initial Relaxation temperature-table pattern is consistent with a recording-start transient and its cause is unknown.
- Standalone HR, EDA, SpO₂ and temperature models perform above majority reference but not comparable with ACC-containing Full. Do **not** equate ablation with physiological irrelevance or timing-shift robustness.
- Place detailed standalone and leave-one-modality-out matrix in Supplementary Table S4/S5. Source: Stage 3 `stage3_scientific_summary.csv`, `statistics/report_table_R3.md`, `final_audit/temperature_start_transient_screen.csv` (last is descriptive/unverified).

**Results 5 — Are the aggregate scores representative across participants and classes? (about 170–250 words).**
- **Figure 4**: participant-level error strip/heatmap (E1/E2 1 min RF Full, ACC-only, No-ACC) plus class-specific confusion counts or two-panel compact alternative. Show counts and denominators.
- One-minute RF Full: E1 1 total error, E2 2 errors; RF No-ACC E1 16, E2 18. Emotional support is 20 true observations in each experiment, not 20 independent stress inductions per participant; RF Full Emotional recall 20/20 in E1/E2, with no false predictions into Emotional in these RF Full one-minute ledgers. Other models may differ in precision even with 20/20 recall; use class-specific precision as well.
- Longer windows exhibit different Cognitive/Emotional confusion structures; report only if verified, with exact counts and no hypothesized physiological mechanism.
- Close Results with a plain evidence summary: high short-window discrimination is closely associated with ACC and retains a qualified pattern under feature simplification; construct-specific stress interpretation remains outside this design.

**Results exclusion rule:** Do not reintroduce the submitted Jaccard/consensus-feature stability results as if updated. They were not recalculated with the corrected nested pipeline. Do not include the 328 inferential contrasts in the main paper. Do not repeatedly restate the fixed-order caveat in each Results paragraph; handle it at the beginning and in Discussion.

### 4.4 Discussion — one coherent argument, not a miniature Results section

**D1 — Principal interpretation (about 180 words).** Lead with the scientific meaning of the substantial Full−No-ACC contrasts and E2 Full/ACC-only agreement, framed as *what information supports task discrimination*. Mention that physiological modalities can remain informative alone while providing no detectable incremental gain over ACC at E2 one minute. Do not call the E1 non-significant difference equivalent. Stronger inference impossible from fixed-order task labels.

**D2 — Duration and task-phase confounding (about 200 words).** Unlike simply adding stationary physiological samples, each longer nested window may contain standing→walking→faster walking, arithmetic→Stroop, anticipation→film. This offers plausible explanations for the shape of ACC-containing curves; the data do not isolate causes. Distinguish high observed one-minute mean, one-to-two-minute plateau/ties, and no demonstrated universal optimum. Name any condition-specific or classifier-specific departures.

**D3 — Relation to prior studies (about 220 words).** Carefully compare with (a) Aydoğan exercise challenge (stronger exercise-confound test), (b) Richer randomized-order demonstration that posture/movement can be a genuine psychosocial stress correlate, (c) *Stress Lingers* on carryover, (d) Chouhan/Yang/Sajid short-window benchmarks, and (e) Ladakis plus previous authors' analyses of the same dataset. The novelty is the **duration-by-sensor-by-representation characterization**, not short windows or generic confounding.

**D4 — Representation, modality and reliability limits (about 180 words).** Restricted features support stability of the *broad observational result*, not estimator validity. The unrecovered extraction recipe, rounded/degenerate columns, downsampled EDA, wrist sensor orientation, the temperature start pattern, and the HR/SpO₂ record-length discrepancy constrain interpretation of individual features and physiological channels. Importantly, HR+SpO₂ ablation is not a temporal shift experiment.

**D5 — Clinical relevance, errors and future designs (about 150 words).** This is a retrospective, task-onset-known classification exercise. One-minute feature duration is not a deployment latency or clinical recommendation. Discuss false alerts/missed detections in possible monitoring systems with hypothetical status only, and recommend independently validated stress ratings/biomarkers, matched-activity designs, randomized or counterbalanced conditions, explicit posture/activity covariates, cross-device onset verification, new populations, and prospective streaming experiments as future work—not claims of completed controls.

**D6 — Limitations and concluding synthesis (about 170–220 words).** n=20 healthy adults, sex imbalance 14M/6F, single fixed task order, no independent label validation, one task observation per class per person, nonindependent expanding windows, unverified exact historical extraction, 1 Hz EDA, unclear sensor synchronization, no new external dataset, no power to infer equivalence. E1 first Relaxation temperature transient, E2 partial protection from that specific segment only. End with one sentence affirming cautious interpretation of early wearable task classification.

**Optional separate Conclusion (no more than 100 words):** State C1+C2+C3 and the main boundary once; do not repeat the entire Discussion. Use if it helps R2-C1–C3 closure and consistency with submitted manuscript.

### 4.5 Methods — reproducibility first; exact subsection order

M1 **Dataset and participants.** PhysioNet Non-EEG v1.0.0; originally developed for assessment/visualization of neurological status, not independent diagnostic stress measurement; 20 healthy participants (14M, 6F; mean ~26.05 years, range 19–33); cite Birjandtalab source and PhysioNet. Do not invent recruitment/exclusion; source the original IRB statement UTD IRB #12-29 and explain secondary deidentified data use, if appropriate under author/journal review.

M2 **Protocol and task labels.** Seven source stages with alternating relaxation (plus 40 s instruction interval); four analysed stage codes 1/2/4/6; E1 classes R/P/C/E, E2 P/C/E, first Relaxation only; fixed task order. Physical 1 min stand, 2 min 1 mph walk, 2 min 3 mph walk/jog; Cognitive 3 min subtraction + 2 min Stroop; Emotional approximately 1 min anticipation then film per source description. Documented subphases are **not precise annotated subphase boundaries**. Stage annotations custom-decoded with consistency checks; official WFDB reader comparison pending. Do not call E2 natural experiment.

M3 **Recorded modalities and timing.** Five sensing modalities/seven channels; Acc/Temp/EDA 8 Hz, HR/SpO₂ 1 Hz, from separate WFDB streams; 6.125-second longer HR/SpO₂ record across all 20, location and cause unknown. Sample indices and stage onset convention; raw streams' sampling alignment and exact historical 1-Hz conversion rule not independently recoverable. The source annotations refer to 8-Hz records; do not assert sample-level sensor synchrony.

M4 **Window construction and data availability.** Onset-anchored prefixes 30, 60, 120, 180, 240, 300 seconds. E1 feature tables: 80 labelled rows per duration, 20/class; E2 subset 60. Do not imply 80 statistically independent people. Document exact known limitation: two source first-Relaxation stages are ~298 s according to current custom decoder, so a nominal 300 s extraction may not be wholly condition-pure in those cases; report how the historical table handled this **only if verified**, otherwise record as an unresolved segmentation-provenance limitation. No raw re-extraction planned. Explain why the six durations are a practical coarse survey of early-to-complete nominal stage duration, not physiological cutoffs, and the 1 min chosen after inspecting observed performance is not a prespecified stopping rule.

M5 **Historical signal processing and feature tables.** Existing six 245-feature tables formed the fixed inputs; 35 descriptors × 7 channels; common 1 Hz historically reported; original filtering, resampling/anti-alias details, artifact thresholds, imputation and complex-estimator settings unrecovered; no invented recipe. All 80×245 windows finite, CSV values rounded; trace exact named descriptors in supplementary provenance. The later Amrita BioSignal Feature Engine does not match the submitted 35-feature schema and **must not be represented as the historical extractor**. Explain reasoned limitation of EDA 1 Hz and short-window entropy. Include restricted elementary descriptors and six ACC-simple descriptors with candidate-column counts.

M6 **Nested participant-independent learning.** Outer LeaveOneGroupOut on participant (20 folds); each outer training set 19 participants; 5-way inner GroupKFold. In each inner training split: fit StandardScaler → zero-variance filter → single-pass deterministic |Pearson r|>0.95 correlation pruning (column-order rule) → ANOVA SelectKBest k=min(10, available) → LR/RF/RBF-SVM/XGB; refit chosen pipeline on all outer-training data and predict held-out participant. Keep exact actual implementation order, grids and scoring as in Stage 1 contract; do not accidentally copy original one-time-before-inner-fold feature-selection description. Distinguish raw input channels from features. State majority-class Dummy for reference.

M7 **Sensor/feature conditions.** 144 primary cells = 2 tasks × 6 durations × 3 sensor sets × 4 models, plus 12 ACC-simple RF; 36 restricted RF; 12 HR+SpO₂ exclusions; 16 RF one-minute individual omission/standalone. Clarify that each sensor ablation was independently fitted under nested splits, and “No-ACC” still includes activity-responsive physiology. Keep primary interpretations centered on prespecified RF contrasts while showing other models' trajectories.

M8 **Evaluation and statistical inference.** Main outcome: participant-mean fixed-class macro-F1, SD, percentile participant-bootstrap CI, exact pairwise positive/negative/zero counts; class support, precision, recall and errors. Separate averaged participant means from pooled class metrics. Exact sign, sign-flip sensitivity, Holm families (P1/S1/D1/D2/C1/R1/R2/R3), exploratory O1. Report revision-post-hoc status. Warn that shared LOSO training sets and nested prefix windows are dependent. Do not reuse original Friedman/Nemenyi/Wilcoxon p values or Cohen d_z if not produced by the revised statistical plan.

M9 **Reproducibility.** Publish revised analysis code/config/feature CSVs or controlled access, split manifests, result ledgers, software versions and plot scripts; preserve historical release and revision run identifiers **in repository documentation/supplement**, not in narrative prose. Specific code/data links only after checking that the cited release actually contains the corrected pipeline. State that original raw-feature generation cannot be exactly reproduced from surviving source. Include Data availability, Code availability, Ethics, Author contributions, Competing interests, AI assistance disclosures per current journal policy and author confirmation.

---

## 5. Figure 1 design decision, including alternative

**Recommendation: Figure 1 = protocol/problem-and-evaluation schematic, with two or three restrained panels.** It should let a non-specialist see why window length can change the represented behaviour. Figure 1 should be referenced in Intro P4 or Results opening **before** any performance curves.

**Concept A — Recommended:**
- **Panel a:** source-stage order as a single left-to-right horizontal timeline. Indicate first Relaxation, Physical, later Relaxation, 40-s instruction segment, Cognitive, later Relaxation, Emotional, fourth Relaxation. Highlight only the four analysed stages (1/2/4/6). Use `first Relaxation` distinctly to avoid suggesting all Relaxation stages used.
- **Panel b:** a stacked expanding-prefix schematic for one generic selected stage with exact 30 s / 1 / 2 / 3 / 4 / 5 min boundaries, overlaid with *documented* phase transitions for Physical (stand, slow walk, faster walk/jog), Cognitive (subtraction, Stroop) and Emotional (anticipation, film). **Documented protocol segments** must not be drawn as independently decoded waveform annotations. Use clearly different strip types to distinguish their descriptive role. Mark approximate film transition, not an exact annotated time.
- **Panel c (optional, small):** Full (all seven channels), No-ACC, ACC-only feature subsets feeding an outer participant-held-out fold with inner grouped tuning. May be omitted if visually congested; put full nested CV diagram in supplement.
- **Takeaway:** “Increasing the observation duration adds signal but can also add new task behaviours; comparisons must therefore be interpreted alongside sensor composition.”
- **Source:** original PhysioNet protocol documentation; `raw_stage_segments.csv` for major onsets (custom decoder); fixed Stage 1 modelling specification. A one-off official WFDB cross-check is preferable before the final exact figure. If not performed, draw only phases verified in source narrative and avoid exact reader-derived onset claims.
- **Caption start:** “Laboratory protocol and onset-anchored evaluation design. (a) The fixed sequence of protocol stages, with the first Relaxation, Physical, Cognitive and Emotional stages used in the present analysis. (b) Six nested observation windows and the documented within-stage task phases; phase boundaries are shown from protocol descriptions rather than independently annotated transitions. (c) The three principal sensor representations and participant-grouped evaluation.” Adjust caption to panels actually included and mention no independently validated stress state.

**Concept B — fallback:** a two-panel diagram showing *the inference gap* (“protocol label” → wrist signals → predicted task label, not stress biomarker) and the Full/ACC-only/No-ACC six-duration evaluation. It is visually simpler but weaker at answering the reviewers' phase-composition concern. Use only if annotation verification or layout problems make Concept A misleading.

**Prohibition:** no stock image, device photograph implying exact unverified hardware, physiological waveform invented from generic data, or a label “first minute = stress onset.”

---

## 6. Final proposed main display manifest

| Item | Single reader takeaway | Main content and units | Grounded source | Caption/visual QA |
|---|---|---|---|---|
| **Fig. 1** Protocol, phase and evaluation design | Window extension changes data quantity **and potentially behaviour** | 2–3 vector panels; stage chronology, nested prefixes, E1/E2, optional ACC sets | PhysioNet protocol; raw stage audit (caveated); Stage 1 spec | Label documented vs annotated, no faux physiological curves; verify line weights/labels and stage durations |
| **Fig. 2** Duration × accelerometry | Early-window ranking differs by sensors | E1 and E2 panels, x=30 s/1–5 min, y=participant mean macro-F1 0–1; RF Full/No-ACC/ACC-only; participant-bootstrap 95% intervals | `stage2_reconstruction/reconstructed_metrics_all_configs.csv` (`arm=main`, `model=rf`) | Same x/y scales, consistent line styles, no “optimal” arrow; note n=20 and nested windows; other classifiers in Supp. Fig. S1 |
| **Table 1** Direct paired effects | Size/uncertainty of ACC dependence and limits of Full-versus-ACC-only | E1/E2 P1 four contrasts, mean difference and 95% participant CI, positive/negative/tied, raw & Holm sign p; model RF, 1 min | `statistics/contrast_results.csv`, family P1 | Exact definitions, paired n=20, Holm family m=4; avoid false equivalence |
| **Fig. 3** Feature robustness | Main observation persists with simpler feature representation | E1/E2 one-minute grouped points/intervals by Full/No-ACC/ACC-only original/restricted; ACC-simple marked separately; optionally difference-by-duration inset if legible | `stage3/stage3_scientific_summary.csv` and S2 ACC-simple rows | Keep one scientific comparison per panel; note descriptor counts and that “not significant” ≠ “equivalent” |
| **Fig. 4** Class/participant errors | Aggregate near-perfect scores hide few but informative failures | RF 1-min per-participant error count or score strip for each sensor representation, plus E1/E2 confusion counts or Emotional support panel | `stage2_reconstruction/participant_scores_long.csv`, RF ledgers, `emotional_1min.csv` | Explicit 20 per class; show n and raw counts; no pooled-window error rates presented as independent observations |

**Main display budget:** 4 figures + 1 table = 5. Optional Table 2 may summarize focused modality ablations **only if** results are unmanageable in Results text; otherwise supplement. Do not duplicate the same metrics in adjacent full tables and figures. Journal presently allows up to eight display items and expects editable tables and separate high-quality figure files.

**No corrected plotting script is in the handoff.** Create new, traceable figure-generation scripts from the result CSVs. This is plot construction, **not a new modelling experiment**. Keep figure legends self-contained but concise; publication artwork should be vector where possible, not generative AI illustrations.

---

## 7. Supplementary Information architecture

**Create a separate, coherent Supplementary Information document** with title, author list, linked numbered sections, and cited source/run provenance. The submitted project lacks a complete actual supplementary manuscript although it references supplementary items; do not retain dead cross-references.

| Proposed section/item | Required evidence | Reviewer purpose |
|---|---|---|
| S1 Dataset/protocol and annotation auditing | participant demographics, stage-duration table, onset mapping/decoder status, record length by sensor | R2-M1/M3/M4/M5, R1-MAJ-5 |
| S2 Feature schema and provenance | all 35 descriptors/channel mapping; known vs unknown formula/parameters; constant/near-constant checks; 1 Hz limitations | R1-MAJ-4, R2-M6/M7 |
| S3 Complete revised modelling specification | outer/inner split schematic, model grids, scaling/pruning/SelectKBest cap, training objective, seeds, versions | R1-MAJ-3, R2-M8/M9 |
| S4 Classifier × duration × sensor tables | full 144-cell corrected grid, SD/CIs, peak/tie window table | R1-MAJ-2, R2-R2/R3 |
| Supplementary Figure S1 | all LR/SVM/XGB Full/No-ACC/ACC-only duration curves; possibly RF repeated only for completeness | consistency across classifiers |
| S5 Exact inference tables | P1/S1/D1/D2/C1/R1/R2/R3 with families, adjustments, zeros and CIs; O1 explicitly exploratory | R2-M11/R3/R10 |
| S6 Feature-representation checks | all 36 restricted RF and 12 ACC-simple RF results, candidate-column counts | R1-MAJ-4 |
| S7 Modality checks | 12 HR+SpO₂ exclusions, 16 omission/standalone comparisons and error ledgers | R1-MAJ-5, R2-R6/R7 |
| S8 Participant/class errors | 20 participants' macro-F1/errors, confusion matrices and all relevant Emotional counts/precision | R2-R1/R4/R5 |
| S9 Descriptive phase/quality screens | ACC dispersion by stage × window; temperature start pattern; reasoned note on custom decoder/source header audit | R1-MAJ-2, R2-R10 and Methods limitations |
| S10 Correction transparency | submitted-versus-corrected values, replaced p-value and unsupported old statistical conclusions | editorial traceability |
| S11 Reproducibility manifest | data source, analysis version identifiers, code release, saved predictions and figure scripts | correction verification |

**Do not** include historically uncorrected Jaccard/stable-feature analyses as new evidence. If they are mentioned at all, describe as superseded historical outputs and keep out of submission manuscript unless necessary to explain a correction to reviewers.

---

## 8. Source-LaTeX surgical delta map

**Authoritative historical source:** `latexsource.zip` → `Manuscript.tex` (~1,330 source lines; also in handoff). Line ranges below refer to this version and are editorial pointers, not manuscript page/line numbers.

| Submitted source location | Action | Instructions |
|---|---|---|
| L25 title, L38 keywords, L40–42 abstract | **REWRITE** | task conditions, ACC, duration; no “temporal sufficiency”, stress detection or one-minute optimum |
| L56–75 Introduction | **REBUILD** | four-paragraph literature-informed argument with updated RQs; retain accurate citations/context |
| L77–223 Background + seven-column literature table | **REMOVE as standalone; SELECTIVELY MOVE** | compress into Intro P2/P3; put a carefully verified comparison table in supplement only if it adds value; don't compare incompatible accuracy metrics |
| L224–281 Methods/Data + Figs 1–2 | **RETAIN verified facts, CORRECT and MERGE figures** | data description, source order, first Relaxation, task phases; remove “synchronized” and unverified physiological mechanisms; new Figure 1 |
| L282–344 Data Segmentation | **REWRITE consequential statements** | remove “five-minute epoch per subject” as universal, “natural experiment”, all subwindows strictly condition pure, and stress-onset assumptions; specify 30 s–5 min prefixes and uncertainty |
| L345–437 Feature Extraction + feature table | **REWRITE provenance; MOVE full table to supplement** | 245 input-table schema, 1 Hz historically reported, unrecovered estimators, restricted set; no Feature Engine attribution |
| L438–529 Classification Pipeline | **REPLACE critical pipeline paragraphs** | nesting of all learned operations inside each inner training split; update sensor grid from only 1 min to all six durations; fixed group splits, models and grids |
| L530–598 Statistical Analyses | **REPLACE** | use exact sign, sign-flip sensitivity, participant bootstrap, Holm frozen families, exploratory O1; remove original Friedman/Nemenyi/Wilcoxon/Cohen d_z claims unless independently regenerated and justified |
| L599–612 Reproducibility | **CORRECT/VERIFY** | revised software versions, current code release, data/features/run outputs; no invalid link claims |
| L613–1206 Results, submitted Tables 3–7, Figures 3–5 | **RECONSTRUCT** | five Results questions and corrected figures/table; do not copy old values or p=0.0455; retire uncorrected feature-consensus and Jaccard claims |
| L1207–1287 Discussion | **REWRITE from approved evidence and new prior art** | interpret findings, alternate explanations, differences from close literature, calibrated practical implications and explicit constraints |
| L1288–1298 Conclusion | **REPLACE with <=100 words or integrate final paragraph into Discussion** | no universal sufficiency, no generalized stress state claim |
| L1299 onward Data/Code, References, contributions, funding, declarations | **VERIFY and UPDATE** | revise GitHub reproducibility release, citations, IRB/deidentified-data declaration, AI-use disclosure, supplement links, final line numbering |

**Conservation rule:** For historical factual descriptions, copy verified content rather than rewriting it in fresh language without reason; for corrected sections, replace globally to prevent old and new methods/numbers coexisting. Do not introduce first-person AI audit voice, local paths or project-management identifiers into submitted manuscript prose.

---

## 9. Reviewer/editor coverage routing

This blueprint maps all 50 editor/reviewer items to manuscript evidence and destinations. The original matrix retains exact source wording and must be used for the point-by-point response. See the full itemized Appendix A at the end of this file and the companion `REVIEWER_TO_SECTION_MAP.csv`.

**Claim A (task labels and construct):** EDITOR-1, R1-MAJ-1, R2-I3/I4, R2-D1/D3/D7/D10, R2-C1. Title/Abstract/Intro P1/Methods M1–M2/Discussion D1+D6/Conclusion.

**Claim B (duration and protocol composition):** EDITOR-2, R1-MAJ-2, R1-MIN-1/2, R2-I1/I2, R2-R2/R3/R10, R2-D4/D7, R2-C1. Figure 1, Figure 2, Results 2, Discussion D2, Methods M2/M4, complete supplementary duration tables.

**Claim C (ACC and modality dependence):** EDITOR-1, R2-M12, R2-R6/R7, R2-D1/D2/D3/D6, R2-C2. Table 1/Figures 2–3, Results 2–4, Discussion D1/D4.

**Claim D (corrected computational integrity):** R1-MAJ-3/4/5, R2-M4–M11, R2-R1/R4/R5, plus provenance concerns. Methods M3–M9, Results 3–5, Supplement S1–S11.

**Claim E (appropriately bounded translation and style):** R2-M13, R2-D5/D8/D9/D10, R2-C3. Discussion D5–D6, concise Conclusion, full editorial final check.

### Response-letter policy

For each reviewer item: (1) quote the original wording; (2) say what changed and why; (3) show the corrected evidence and uncertainty; (4) state any unresolved limitation explicitly; (5) point to final revised manuscript **page and line** and Supplement page/line. Do not produce final page/line citations until the final compiled revision exists. Keep the explanation of historical p-value and nested-selection correction in the response letter and a brief transparency statement in manuscript Methods/Results, rather than framing the paper as a code audit.

---

## 10. Bounded issues and explicit decisions

| Issue | Severity for writing | Decision/action |
|---|---|---|
| Central title/claim | **Author approval required** | Proposed above; approve wording before Stage 4 |
| E2-first narrative versus E1 presentation | **Author approval required** | E2 is the cleanest active-task ACC-dependence illustration; report E1 beside it, not as disposable validation. Acknowledge E2 still fixed order and activity confounded |
| Annotation decoder | **Narrow verification** | Check one-to-one against official WFDB for 20 `.atr` files if feasible; without check, Figure 1 shows only source-documented timing and the Methods acknowledge custom decoding |
| Initial Relaxation temperature transient | **Boundary on interpretation** | Feature-table screen shows Temp minimum <25 °C for 20/20 first Relaxation at >=1 min; do not diagnose “sensor warm-up” without waveform evidence. Avoid claim of stress-specific incremental Temp information. Waveform inspection optional only if authors want that claim |
| Two ~298-s initial Relaxation stages | **Methods accuracy issue** | Do not say all 300-s windows were condition-pure. One bounded trace of historical last-window handling if available; otherwise disclose unknown. Do not silently re-extract |
| Six-second inter-record duration discrepancy | **Honest limitation** | Magnitude verified; its location cannot be inferred; HR+SpO₂ exclusion does not show shift robustness. No shift experiment required by agreed scope |
| Original complex feature parameters | **Honest limitation** | Restrict conclusion to feature-set robustness; no claim of numerical reproduction of original feature-extraction algorithm |
| One-minute E1 Full−ACC-only contrast | **Inferential caution** | +0.0667, four discordant participants, Holm p=0.25; do not call physiological gain significant or absent |
| Revised code release | **Submission gate** | Confirm revised public repository or stable release includes nested pipeline, frozen feature inputs/configs, figures/statistics and dependencies |
| Figures and supplement | **Required production work** | Regenerate from corrected CSVs, not historical `joblib` images; make standalone supplement, including audit tables and correct cross-references |

**Do not order new training runs** because another reviewer/AI proposes an interesting contrast. Reopen analysis only if a demonstrable mapping/statistical error invalidates a central result or an essential reviewer request truly cannot be addressed by accurate boundaries; log a scoped correction rather than resuming unrestricted exploration.

---

## 11. Manuscript production sequence and four quality gates

**Stage A — Claim and figure sign-off (this document).** Corresponding author approves title/central sentence, E2 prominence, 4-figure/1-table design, and decisions about the first Relaxation temperature caveat. Record explicitly in a `PAPER_BRIEF.md`. *Gate: named scientific claims are evidence-linked and no major contradictory result omitted.*

**Stage B — Method/figure production (Work or Cowork, bounded).** Preserve originals; prepare corrected Figure 1–4 and Table 1 using source CSVs, file/run manifests, and matching supplementary tables. Rewrite the detailed Methods and numerical Results **only**, with checked values and in-text figure/table references. No new modelling. *Gate: independent CSV-to-display reconciliation, complete class/participant counts, compilation check, no superseded table or p-value survives.*

**Stage C — Narrative reconstruction.** Write Introduction and Discussion around the approved central claim and the verified closest literature; then draft Abstract, title, concise Conclusion, supplementary manuscript and all statements. *Gate: each paragraph has one scientific job, every prior-work comparison sourced, no unsupported construct/causal/real-time claim, the paper reads as one article rather than point-by-point defence.*

**Stage D — Reviewer responses and submission QA.** Produce exact 50-item response closure, tracked/marked revision if journal/editor asks, clean single-column numbered-page manuscript, separate figure files, single supplement PDF, code/data link audit, declarations and AI assistance statement. Commission **one** genuinely independent, unprimed editorial review and then adjudicate only material issues; stop when hard gates pass.

### Six hard STOP gates (all required)

1. Corrected analysis verified; 144 primary + 12 ACC-simple + 36 restricted runs documented, focused checks appropriately bounded.
2. Every displayed number/CI/p-value/figure traceable to a frozen analysis source and participant-linked ledger.
3. Both editorial priorities and all 48 reviewer comments have a completed response or explicit consequence-aware limitation with final manuscript location.
4. All central claims are construct-disciplined: no stress-specific physiology, activity/order causality, unique one-minute sufficiency, unverified feature estimator or timing shift claims.
5. Small-sample, ties/zeros, exact paired inference, bootstrap and Holm families interpreted accurately; historical p=0.0455 and other superseded values corrected.
6. Clean and revised documents, supplement, response and code/provenance checked; no AI/internal-source leakage, invalid citations, stale figure references or LaTeX compilation problems.

**Reopen exception:** mathematical/data error, new contrary evidence, unaddressed *material* editor demand, or an actual submission inconsistency. Not an optional improvement idea.

---

## 12. Verified literature positioning — targeted citation plan

The citations below were checked against publisher, PubMed, IEEE DOI or primary repository pages on 1 November 2026. They form an **editorially selected** set, not a claim of systematic-review completeness. Each should receive a proper `.bib` record with verified authors, title, year, journal/conference, volume/pages where available and DOI. Do not invent citation keys; merge the `.bib` safely.

| Source, verified link | Exact purpose and limits | Placement |
|---|---|---|
| Aydoğan & Villagra Povina (2026), *Stress or arousal? Exercise confounding in wearable stress detection*, Med Eng Phys 147 095021, [DOI](https://doi.org/10.1088/1873-4030/aea41e) | A matched **exercise-as-active-confound** test; more direct stress-specificity evaluation than the present ACC ablation. Not the same objective. | Intro P3, Discussion D3 |
| Gutierrez Maestro, Banaee & Loutfi (2023), *Stress Lingers*, [DOI](https://doi.org/10.1109/IEEECONF58974.2023.10404878) | WESAD task-order/priming and later amusement confusion; does **not** empirically identify the order effect in our non-counterbalanced cohort | Intro P3, Discussion D3/D6 |
| Richer et al. (2024), *Machine learning-based detection of acute psychosocial stress from body posture and movements*, Sci Rep 14:8251, [DOI](https://doi.org/10.1038/s41598-024-59043-1) | Randomized-order stress/control evidence that movement can be an informative stress-linked behaviour, not automatically “artifact” | Intro P3, Discussion D3 |
| Chouhan (2026), *Supervised information gain-based feature selection for multimodal physiological signals in stress prediction*, Sci Rep 16:12169, [DOI](https://doi.org/10.1038/s41598-026-41734-6) | Prior multimodal feature selection and short-window stress benchmarking; not proof of construct validity | Intro P2 |
| Sajid et al. (2026), *StressNet: Neuromorphic multimodal stress recognition from wearable physiological signals*, Sci Rep, [DOI](https://doi.org/10.1038/s41598-026-71273-z) | Current short-window/high-score model precedent; methodological differences prevent numerical head-to-head inference | Intro P2 |
| Yang et al. (2025), *A deep learning approach to stress recognition through multimodal physiological signal image transformation*, Sci Rep 15:22258, [DOI](https://doi.org/10.1038/s41598-025-01228-3) | Representation-focused benchmark; distinguish model advance from interpretation of label validity | Intro P2 |
| Van Der Donckt et al. (2024), *Mitigating data quality challenges in ambulatory wrist-worn wearable monitoring*, Sci Rep 14:17545, [DOI](https://doi.org/10.1038/s41598-024-67767-3) | Data quality, artifacts, missingness, missing windows, reproducibility; not directly our stress experiment | Methods M5, Discussion D4 |
| Shiotani et al. (2025), *Standard deviation of pulse pressure measured using wearable devices improves the estimation of acute psychological stress*, Sci Rep 15:40964, [DOI](https://doi.org/10.1038/s41598-025-24704-2) | Contrast with papers using additional stress/control validation; verify specific reference measures before writing detailed comparisons | Intro P1 or Discussion D5 |
| Ladakis, Fotopoulos & Chouvarda (2025), *Integrative Analysis of Open Datasets for Stress Prediction*, J Med Biol Eng 45:385–399, [DOI](https://doi.org/10.1007/s40846-025-00958-z) | Important prior analysis of **same** Non-EEG dataset; distinguish data set use from current duration×sensor contribution | Intro P4 |
| Pinge et al. (2024), *Detection and monitoring of stress using wearables: a systematic review*, Front Comput Sci 6:1478851, [DOI](https://doi.org/10.3389/fcomp.2024.1478851) | Broad scope and stress monitoring limitations | Intro P1 |
| Sharma, Janakiraman & Chen (2026), *Machine Learning Frameworks for Wearable-Based Stress Modeling in Naturalistic Settings: Scoping Review*, JMIR mHealth uHealth 14:e76632, [DOI](https://doi.org/10.2196/76632) | Label validity, input/output-window distinction, leakage and validation standards | Intro P1/P2, Discussion D5 |
| *Investigating Effects of the Window Size on Stress Detection Through Machine Learning* (2025), [DOI](https://doi.org/10.1109/ACDSA65407.2025.11166271) | Direct window-size precedent; confirm its precise dataset/signal split before comparing values | Intro P2 |
| *Robust Wearable Stress Detection using Physiological Feature Engineering and Subject-Independent Evaluation* (2026), [DOI](https://doi.org/10.1109/SmartComp-Companion70724.2026.00018) | Multiple LOSO sliding windows and task-transition errors; do not assume identical window definition | Intro P2, Discussion D2 |
| Birjandtalab et al. (2016), *A Non-EEG Biosignals Dataset for Assessment and Visualization of Neurological Status*, [dataset page](https://physionet.org/content/noneeg/1.0.0/) | Original protocol, official stage definitions and original IRB statement. **Primary evidence** for Figure 1 and Methods | Methods M1–M4 |
| Feng & Narayanan (2024), *Understanding Stress, Burnout, and Behavioral Patterns in Medical Residents Using Large-scale Longitudinal Wearable Recordings*, [DOI](https://doi.org/10.1109/EMBC53108.2024.10782414) | Behavioural signals can be linked to separately measured stress/self-report outcomes; indirect to laboratory windows | Optional Discussion D3/D5 |

**Citation priority:** core 10–13 sources above + original dataset and genuinely relevant existing manuscript citations, not a forced numerical citation quota. Verify the submitted bibliography's historic Non-EEG papers (Kaya, Udhayakumar, Iyer, KV) before comparing datasets, modalities or numeric scores. Do not copy a long standalone literature table of heterogeneous accuracies into the main article.

**Scientific Reports production rules (current):** [submission guidelines](https://www.nature.com/srep/author-instructions/submission-guidelines): recommended Article main text ≤4,500 words excluding Abstract/Methods/References/legends, Abstract ≤200 words, title ≤20 words, ≤8 main display items, no graphical abstract, all revised text in a LaTeX/Word file rather than an article-text PDF, single-column nonjustified revision with numbered pages, separate individual figure files and combined supplementary PDF. The recommended reading order is Introduction, Results, Discussion, Methods; Discussion need not be subdivided. Journal requires AI use documented appropriately and LLMs not named as authors. Do not confuse these *Scientific Reports* recommendations with more restrictive **Nature** journal formatting rules.

---

## 13. Explicit task contract for the writing assistant

**The immediate authorized output is NOT a redrafted manuscript.** It is final approval of this Blueprint, followed by a bounded Stage B implementation. Once approved, hand the writing system this task statement:

> Use the approved `Stress_Manuscript_Reconstruction_Blueprint.md`, the two source ZIPs, the verified Stage 2/3 output CSVs and the original reviewer matrix as authoritative. Preserve the submitted source untouched and create a revised manuscript tree. In the first writing pass, generate only (i) corrected Methods, (ii) descriptive Results with figures/tables rebuilt from verified CSVs, (iii) a linked supplementary skeleton populated with completed supporting tables, and (iv) a claim-to-result numerical reconciliation report. Do not rewrite Introduction/Discussion/Abstract before Methods/Results verification, do not run new model experiments, do not invent missing preprocessing or task-phase timings, and do not copy superseded statistics. Stop at the writing-stage evidence gate and return changed files plus a list of genuine blockers.

After verifying this output, run a separate Introduction/Discussion/Abstract pass, then a separate 50-item response/QA pass. The final independent reviewer should receive only a clean manuscript, supplement and neutral venue instructions, not this document's preferred framing or internal status reports.

---

## Appendix A — Complete reviewer/editor-to-section routing (50 items)

The following table is generated from the handoff closure matrix. `Status at handoff` is **not** a claim that the submitted response has been written; it reflects evidence maturity. Reviewers' full wording is in the source comment files. The final response letter needs real new page/line coordinates.

| ID | Concern | Required manuscript location | Status at handoff |
|---|---|---|---|
| EDITOR-1 | Does performance reflect physiological stress or task movement/posture/behavioural context? | Abstract, Results (sensor dependence), Discussion, Limitations | Partial |
| EDITOR-2 | Can one minute be called optimal/sufficient? | Abstract, Results (duration), Discussion, Conclusion | Partial |
| R1-MAJ-1 | Labels are task conditions, not validated stress | Title, Abstract, Introduction, Methods (labels), Limitations, Conclusion | Pending |
| R1-MAJ-2 | One-minute result confounded by temporal task structure | Results (duration), Discussion, Limitations | Partial |
| R1-MAJ-3 | Feature selection not nested in tuning | Methods (validation), Results (corrected vs submitted note) | Complete |
| R1-MAJ-4 | Complex features in very short windows | Methods (features), Limitations | Partial |
| R1-MAJ-5 | Cross-device alignment (6.125 s) | Methods (data), Limitations | Partial |
| R1-MIN-1 | Operational definition of temporal sufficiency | Methods (definitions), Discussion | Partial |
| R1-MIN-2 | 'One-minute optimum' with ties | Results, Figure labels, Table flags | Complete |
| R2-I1 | Early-window/latency literature | Introduction/Background, comparison table | Pending |
| R2-I2 | Why these six windows? | Methods (windows) | Partial |
| R2-I3 | Meaning of 'stress state' vs task condition vs response | Introduction, Methods | Pending |
| R2-I4 | Cautious clinical/practical relevance | Introduction, Discussion | Pending |
| R2-I5 | Hypotheses for the four research questions | Introduction, Methods (statistics) | Pending |
| R2-M1 | Succinct dataset description | Methods (dataset) | Partial |
| R2-M2 | Small sample/power; why this dataset | Methods, Limitations | Partial |
| R2-M3 | Fixed task order confound | Methods, Limitations, Discussion | Partial |
| R2-M4 | Onset annotation; window anchoring; exclusions | Methods (segmentation) | Partial |
| R2-M5 | 6.125-s discrepancy | Methods, Limitations | Partial |
| R2-M6 | Preprocessing description | Methods (preprocessing), Limitations | Partial |
| R2-M7 | Justify 1 Hz EDA | Methods, Discussion | Partial |
| R2-M8 | Feature-selection procedure | Methods (classification pipeline) | Complete |
| R2-M9 | Scaling/tuning/model selection per fold | Methods | Complete |
| R2-M10 | Class imbalance | Methods (evaluation) | Complete |
| R2-M11 | Statistical procedures; multiplicity | Methods (statistics), Results | Complete |
| R2-M12 | Control for activity/posture | Results, Limitations | Partial |
| R2-M13 | Retrospective vs real-time | Methods, Discussion | Pending |
| R2-R1 | Variability across held-out participants | Results tables/figures | Complete |
| R2-R2 | 'Most consistently effective' across classifiers/settings | Results, Discussion | Partial |
| R2-R3 | Was 1 min statistically superior? | Results (duration), Discussion | Complete |
| R2-R4 | Perfect Emotional recall and n | Results (class-level) | Complete |
| R2-R5 | Emotional performance across participants | Results | Complete |
| R2-R6 | Ablation | Results (ablation) | Complete |
| R2-R7 | EDA/SpO₂ not in consensus sets | Results, Discussion | Partial |
| R2-R8 | Sensitivity to fixed order | Limitations | Partial |
| R2-R9 | Observation vs mechanism | Results, Discussion | Pending |
| R2-R10 | Reliability and explanation of decline at longer windows | Results, Discussion | Partial |
| R2-D1 | Stress vs task identity | Discussion | Partial |
| R2-D2 | ACC-only RF ≈ Full | Discussion | Partial |
| R2-D3 | Avoid claiming physiology unnecessary | Discussion | Pending |
| R2-D4 | Emotional stimulus specificity | Discussion | Partial |
| R2-D5 | Small, sex-imbalanced, healthy cohort | Discussion, Limitations | Pending |
| R2-D6 | 1 Hz EDA and wrist placement | Discussion | Partial |
| R2-D7 | Fixed recommendation or candidate operating point | Discussion, Conclusion | Pending |
| R2-D8 | False-positive/negative consequences | Discussion | Pending |
| R2-D9 | Future activity-controlled designs | Discussion | Pending |
| R2-D10 | Generalisability of macro-F1 | Discussion, Limitations | Pending |
| R2-C1 | No universal one-minute claim | Conclusion | Pending |
| R2-C2 | ACC-only RF vs Full: scope of 'reproduced' | Conclusion | Pending |
| R2-C3 | Conciseness | Conclusion | Pending |

---

## Appendix B — Evidence file shortcuts

| Scientific item | Primary handoff file |
|---|---|
| Corrected 144-cell grid and 1-min scores | `figure_data/stage2_reconstruction/reconstructed_metrics_all_configs.csv` |
| All six-duration peaks and ties | `figure_data/stage2_reconstruction/peak_window_by_cell.csv` |
| Principal paired P1 contrasts | `figure_data/statistics/contrast_results.csv (family P1)` |
| Corrected statistical report | `figure_data/statistics/REVISION_STATISTICAL_RESULTS.csv` |
| Exploratory duration omnibus | `figure_data/statistics/omnibus_O1_results.csv` |
| Restricted and focused modality analyses | `figure_data/stage3/stage3_scientific_summary.csv` |
| Participant macro-F1 scores | `figure_data/stage2_reconstruction/participant_scores_long.csv` |
| Emotional class support/false predictions | `figure_data/stage2_reconstruction/emotional_1min.csv` |
| RF one-minute confusion counts | `figure_data/one_minute_rf_ledgers/` |
| Stage phase descriptive ACC summaries | `figure_data/final_audit/window_phase_descriptives.csv` |
| First-Relaxation temperature flag | `figure_data/final_audit/temperature_start_transient_screen.csv` |
| Methods provenance | `04_METHODS_AND_PROVENANCE.md` |
| Reviewer closure | `05_REVIEWER_CLOSURE_MATRIX.md` |
| Unresolved decisions | `07_UNRESOLVED_DECISIONS.md` |
| Manuscript LaTeX | `manuscript_source/Manuscript/Manuscript.tex` |

All relative paths in this appendix are relative to the extracted `handoff/` ZIP root and serve as **internal production references**; they must not appear in the submitted manuscript.
