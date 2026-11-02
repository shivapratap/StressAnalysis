# Reviewer response matrix

This working matrix preserves all 48 substantive comments from the supplied Word document and maps each to the work packages in `REVISION_PLAN.md`. Reviewer 2 comments were unnumbered in the source; I, M, R, D and C identify its Introduction, Methods, Results, Discussion and Conclusion sections. These identifiers are working references, not original reviewer numbering.

Status for every item: **Planned**. No new analysis or manuscript response is represented as completed. Final response letters should add verified revision page and line numbers after the new analyses and manuscript are finished.

The editor prioritises movement versus physiological stress and the interpretation of the one-minute duration. Address these through WP1, WP3 and WP6, supported by corrected nesting, feature validity and timing analyses.

## R1-MAJ-1 Reviewer 1 Major comments

> 1. The ground truth represents task conditions rather than independently validated stress states The class labels are inherited directly from the experimental protocol stages (Physical, Cognitive, and Emotional stress). There does not appear to be an independent participant-level measure confirming that the corresponding stress state was present, particularly during the early 30-second and one-minute windows. The manuscript acknowledges this issue, but the terminology still frequently implies classification of physiological “stress states.” The distinction is important because the strong accelerometer contribution indicates that the models are primarily distinguishing behavioural/task contexts. Unless independent stress-validation measures are available, I recommend consistently framing the outcomes as task-induced stress conditions or labelled protocol states, rather than demonstrated physiological stress states. The title, Abstract, and Conclusion should reflect this distinction.

**Work packages:** WP1.

**Planned response and action:** Reframe the target as labelled protocol conditions; inspect original stress-validation measures without assuming they exist.

**Evidence required to close:** Consistent title, Abstract and Conclusion; explicit label origin and validation limits.

## R1-MAJ-2 Reviewer 1 Major comments

> 2. The one-minute result is strongly confounded by the temporal structure of the tasks The physical-stress stage changes qualitatively over time: the first minute consists primarily of standing, followed by walking and then faster walking/jogging. Consequently, the expanding windows do not simply contain “more data”; they progressively incorporate different behaviours. The decline in classification performance at longer windows may therefore reflect increasing within-class behavioural heterogeneity rather than a physiological optimum at one minute. This is particularly important because accelerometer features dominate the one-minute models. I recommend extending the accelerometer ablation analysis across the temporal windows, rather than evaluating Full, No-ACC, and ACC-only configurations only at one minute. This would establish whether the reported temporal pattern persists when task-related movement information is removed. If this is not feasible, the interpretation of one minute as an optimal or sufficient observation duration should be further qualified.

**Work packages:** WP3, WP6.

**Planned response and action:** Run Full, No-ACC and ACC-only across six windows in E1/E2 with fully nested fitting; examine phase changes.

**Evidence required to close:** Duration-by-sensor curves and paired contrasts support the revised interpretation.

## R1-MAJ-3 Reviewer 1 Major comments

> 3. Classification Pipeline: Feature selection is not fully nested within hyperparameter optimization Feature selection using SelectKBest is performed once using the entire outer-training fold before the inner GroupKFold procedure used for hyperparameter optimization. Consequently, the labels of participants subsequently used as inner-validation cases have already contributed to feature selection. The held-out outer participant remains independent, so this does not constitute direct leakage into the final LOSO test subject. However, the procedure is not fully nested with respect to hyperparameter selection. Ideally, scaling, pruning, and supervised feature selection should be refitted within each inner-training fold during hyperparameter optimization. I recommend either repeating the analysis with the complete preprocessing/feature-selection pipeline nested within the inner cross-validation or providing a clear justification and revising statements describing the procedure as fully leakage-controlled.

**Work packages:** WP2.

**Planned response and action:** Place all learned preprocessing and selection inside grouped inner cross-validation, then refit on outer training participants.

**Evidence required to close:** Verified fit boundaries and complete corrected LOSO outputs; old results labelled as baseline.

## R1-MAJ-4 Reviewer 1 Major comments

> 4. Feature Extraction: Reliability of complex features in very short windows requires clarification The feature set includes entropy, complexity, fractal, and frequency-domain measures, while the signals were resampled to 1 Hz and the shortest windows contain only approximately 30 or 60 samples. Several such features can be highly sensitive to sequence length and parameter selection. Please provide sufficient methodological detail to establish that each feature is valid at the shortest window lengths, including relevant parameter settings and handling of features that cannot be reliably estimated. This is particularly important because the central analysis directly compares models constructed from windows with substantially different numbers of observations.

**Work packages:** WP0, WP4.

**Planned response and action:** Recover exact estimator implementations and parameters; audit minimum lengths and run a justified restricted-feature sensitivity.

**Evidence required to close:** Feature validity appendix covers all 35 descriptors; unsupported features or claims removed.

## R1-MAJ-5 Reviewer 1 Major comments

> 5. Methods and Limitations: Cross-device temporal alignment may be important for the shortest windows The HR/SpO2 and EDA/temperature/accelerometer recordings differ in duration by 6.125 seconds, and the location of this discrepancy is unknown. This represents a non-trivial proportion of a 30-second or one-minute observation window. Because the paper specifically focuses on temporal sufficiency from annotated task onset, I recommend evaluating whether plausible temporal shifts between the two recording streams materially alter the short-window results. If this cannot be assessed, the potential impact on temporal alignment should be more explicitly connected to the interpretation of the 30-second and one-minute analyses.

**Work packages:** WP0, WP5.

**Planned response and action:** Audit records and annotations and re-extract features under plausible relative timing shifts.

**Evidence required to close:** Short-window timing sensitivity, or an explicit inability to test and corresponding claim reduction.

## R1-MIN-1 Reviewer 1 Minor comments

> 1. Methods: Operational definition of “temporal sufficiency” The manuscript would benefit from a clearer operational definition of what constitutes a “sufficient” window. At present, the one-minute window is primarily identified because it produces the highest or near-highest observed performance. Please distinguish an empirically best-performing window from a formally defined sufficiency criterion.

**Work packages:** WP1, WP6.

**Planned response and action:** Distinguish an observed early operating point from formal sufficiency; formal claims require justified thresholds and margins.

**Evidence required to close:** No best-mean or nonsignificant comparison is treated as proof of sufficiency.

## R1-MIN-2 Reviewer 1 Minor comments

> 2. Results and Discussion: “One-minute optimum” For LR in the three-class experiment, one- and two-minute performance is identical. The manuscript generally acknowledges this, but terminology such as “one-minute optimum” should be avoided where the results support a one-to-two-minute plateau rather than a unique optimum.

**Work packages:** WP6, WP7.

**Planned response and action:** Report all tied maxima and the E2 LR plateau if it persists; replace the figure annotation “1-min optimum”.

**Evidence required to close:** Text, plotted labels and table flags agree about ties and uncertainty.

## R2-I1 Reviewer 2 Introduction and Background

> Please provide more information about existing studies investigating early-window classification, latency, and the temporal evolution of wearable-based stress evaluation.

**Work packages:** WP7.

**Planned response and action:** Review primary early-window, latency and temporal-response studies; compare outcome labels and participant validation.

**Evidence required to close:** Expanded Background and a focused comparison table with verified sources.

## R2-I2 Reviewer 2 Introduction and Background

> Why were observation windows of 30 seconds, 1, 2, 3, 4, and 5 minutes selected? Please provide a clear justification for these specific window durations.

**Work packages:** WP1.

**Planned response and action:** Explain the coarse duration grid and its relation to five-minute epochs and behavioural transitions; verify the historical rationale.

**Evidence required to close:** Methods explains every window duration without inventing an original rationale.

## R2-I3 Reviewer 2 Introduction and Background

> The authors should clarify the conceptual meaning of the term “stress state” in this study. The Introduction should distinguish between task-condition classification, stressor-type classification, and the detection of an underlying psychological or physiological stress response.

**Work packages:** WP1.

**Planned response and action:** Define task-condition prediction, stressor-type prediction and independently measured stress response separately.

**Evidence required to close:** Introduction and labels consistently identify the actual target.

## R2-I4 Reviewer 2 Introduction and Background

> The clinical and practical relevance of the findings should be stated cautiously. Although shorter observation windows may support lower-latency systems, classification performance under a controlled experimental protocol does not, by itself, establish real-time usefulness or clinical validity.

**Work packages:** WP1, WP7.

**Planned response and action:** Bound practical relevance to retrospective known-onset classification; distinguish observation duration from deployment latency.

**Evidence required to close:** No clinical or real-time validity inferred from laboratory macro-F1.

## R2-I5 Reviewer 2 Introduction and Background

> What hypothesis or hypotheses were proposed to address the four research questions posed in the study?

**Work packages:** WP1.

**Planned response and action:** State whether the four original questions were exploratory; identify revision hypotheses transparently.

**Evidence required to close:** No retrospective hypothesis is presented as originally prespecified.

## R2-M1 Reviewer 2 Methods

> Please provide a succinct description of the dataset, including its original purpose, participant recruitment process, inclusion and exclusion criteria, demographic characteristics, sensor hardware, sampling rates, and experimental protocol.

**Work packages:** WP0, WP7.

**Planned response and action:** Recover original dataset purpose, recruitment, eligibility, demographics, hardware, rates and protocol from primary documentation.

**Evidence required to close:** Dataset summary with source citations; unavailable details explicitly not reported.

## R2-M2 Reviewer 2 Methods

> The implications of the relatively small sample size of 20 participants for statistical power should be discussed. The authors should also explain how and why this particular dataset was selected for the present study.

**Work packages:** WP6, WP7.

**Planned response and action:** Explain precision and power limitations of 20 participants and the rationale for selecting the dataset.

**Evidence required to close:** Participant-based uncertainty and limitations; no post-hoc power claim based on observed significance.

## R2-M3 Reviewer 2 Methods

> The fixed task order represents a major methodological limitation. Because Relaxation, Physical Stress, Cognitive Stress, and Emotional Stress were presented in a predetermined sequence, task condition is potentially confounded with time within the experimental session. The authors should clarify whether the original study included washout or rest periods between conditions and whether any measures were taken to account for potential carryover effects, fatigue, habituation, or anticipation.

**Work packages:** WP5.

**Planned response and action:** Document actual inter-task rest periods and the inability to disentangle task identity from order.

**Evidence required to close:** Protocol timeline and explicit carryover, fatigue, habituation and anticipation caveat.

## R2-M4 Reviewer 2 Methods

> The authors should clarify how task onset was annotated, whether the observation windows were extracted relative to the same onset marker across all modalities, and whether any samples or windows were excluded due to missing data or insufficient recording duration.

**Work packages:** WP0, WP5.

**Planned response and action:** Trace annotations through modality time bases and list sample/window losses with reasons.

**Evidence required to close:** Subject-by-stage duration and exclusion audit; verified onset assumptions.

## R2-M5 Reviewer 2 Methods

> There appears to be a 6.125-second difference in the total recording duration between the EDA/temperature/accelerometer signals and the HR/SpO₂ signals for every participant. The authors should investigate and report the likely source of this discrepancy. Alternatively, a sensitivity analysis should be provided to demonstrate that this difference does not materially affect the results.

**Work packages:** WP5.

**Planned response and action:** Investigate the duration discrepancy and run scenario-based HR/SpO2 shifts if raw reconstruction succeeds.

**Evidence required to close:** No unsupported claim that 6.125 seconds is a measured start offset.

## R2-M6 Reviewer 2 Methods

> The preprocessing pipeline should be described in sufficient detail, including filtering, artifact removal, resampling, signal-quality assessment, handling of missing values, normalization, and the specific preprocessing applied to each sensing modality.

**Work packages:** WP0, WP4.

**Planned response and action:** Recover modality-specific filtering, artifacts, quality checks, resampling, missingness and normalisation.

**Evidence required to close:** Executable processing description with parameters and provenance.

## R2-M7 Reviewer 2 Methods

> The decision to downsample the EDA signal to 1 Hz should be justified. Although this may be appropriate for certain analyses, downsampling may remove temporal information relevant to phasic electrodermal responses.

**Work packages:** WP4.

**Planned response and action:** Justify the common 1 Hz grid and, where feasible, test native-rate EDA at key windows.

**Evidence required to close:** EDA limitation acknowledged; any causal attribution to downsampling supported by a comparison.

## R2-M8 Reviewer 2 Methods

> The feature-selection procedure requires further clarification. The authors should state the exact selection method, the number of selected features, the selection criterion, and whether feature selection was performed independently within each training fold to prevent information leakage.

**Work packages:** WP2.

**Planned response and action:** Specify ANOVA F ranking, capped k=10, deterministic correlation threshold and training-only fitting at both levels.

**Evidence required to close:** Pipeline diagram, settings and fold-specific selected-feature records.

## R2-M9 Reviewer 2 Methods

> The authors should clarify whether feature scaling, hyperparameter tuning, and model selection were performed independently within each leave-one-subject-out training fold.

**Work packages:** WP2.

**Planned response and action:** Nest scaling and hyperparameter selection inside inner participant splits; explain any classifier/window selection.

**Evidence required to close:** Recorded search grids and best settings; no selection using outer test performance.

## R2-M10 Reviewer 2 Methods

> The authors should explain how class imbalance was assessed and how it was addressed during model training and evaluation.

**Work packages:** WP0, WP6.

**Planned response and action:** Report 20 observations per class and one of each class per participant, with E2 exclusions.

**Evidence required to close:** Balanced class counts documented; demographic imbalance discussed separately.

## R2-M11 Reviewer 2 Methods

> Please include appropriate statistical procedures for comparing the different observation windows and classifiers. The authors should clarify which statistical tests were used and how multiple comparisons, if applicable, were handled.

**Work packages:** WP6.

**Planned response and action:** Specify paired window/classifier tests, exact handling of ties, uncertainty and multiplicity families.

**Evidence required to close:** Complete statistical methods and all comparison results, including nonsignificant ones.

## R2-M12 Reviewer 2 Methods

> Since accelerometer-derived features appear to dominate the classification results, an explicit analysis controlling for physical activity or posture would substantially strengthen the study. This would help determine whether the observed classification performance reflects stress-related physiological changes or differences in movement and activity between task conditions.

**Work packages:** WP3, WP5.

**Planned response and action:** Extend ACC conditions across windows and add focused task-subset/phase sensitivities.

**Evidence required to close:** Movement dependence assessed while acknowledging that No-ACC does not eliminate activity effects.

## R2-M13 Reviewer 2 Methods

> The authors should clearly distinguish between a retrospective analysis of pre-segmented data and a real-time streaming implementation. In particular, the discussion should clarify whether the proposed approach has been evaluated under real-time conditions or whether the reported results only demonstrate the feasibility of classification using retrospectively segmented recordings.

**Work packages:** WP1, WP7.

**Planned response and action:** State that epochs were segmented retrospectively using known onset markers.

**Evidence required to close:** Streaming, onset detection and end-to-end latency explicitly unevaluated.

## R2-R1 Reviewer 2 Results

> Please include measures of variability across held-out participants, such as confidence intervals, standard deviations, or other appropriate measures of dispersion.

**Work packages:** WP6.

**Planned response and action:** Report mean participant macro-F1, SD and 95% uncertainty for the principal conditions.

**Evidence required to close:** Participant variability visible in main results and full supplement.

## R2-R2 Reviewer 2 Results

> The claim that the one-minute observation window was the most consistently effective interval should be supported by a clear comparison across all classifiers and both classification settings.

**Work packages:** WP3, WP6.

**Planned response and action:** Present the complete classifier-by-window results for both class settings after nesting correction.

**Evidence required to close:** The consistency claim follows corrected values and includes ties.

## R2-R3 Reviewer 2 Results

> The Results should clarify whether the one-minute window was statistically superior to the 30-second, two-minute, and longer observation windows, or whether it was selected as a practical operating point based on a combination of classification performance and reduced observation time.

**Work packages:** WP6.

**Planned response and action:** Add direct one-minute versus each alternative-window contrasts and separate practical choice from superiority.

**Evidence required to close:** No unique optimum inferred solely from a maximum mean or comparisons against five minutes.

## R2-R4 Reviewer 2 Results

> The interpretation of perfect recall for the Emotional condition should be accompanied by the number of samples or epochs on which this result was based, as perfect performance may be sensitive to a small sample size.

**Work packages:** WP6.

**Planned response and action:** Report Emotional true-positive counts and denominator for every relevant classifier and class configuration.

**Evidence required to close:** Submitted 20/20 support verified against corrected predictions; no inflated replication count.

## R2-R5 Reviewer 2 Results

> The authors should report whether the strong classification performance for the Emotional condition was consistent across all held-out participants or whether it was driven primarily by a subset of participants.

**Work packages:** WP2, WP6.

**Planned response and action:** Export participant-linked predictions and show correctness of each Emotional case.

**Evidence required to close:** Participant-specific error/support display, including false predictions into Emotional.

## R2-R6 Reviewer 2 Results

> Ablation analyses would strengthen the claims regarding the contribution of different sensing modalities. For example, the authors could evaluate model performance after systematically removing individual modalities or groups of modalities.

**Work packages:** WP3.

**Planned response and action:** Add leave-one-modality-out HR, EDA, SpO2 and temperature comparisons at selected early windows.

**Evidence required to close:** Incremental modality effects reported with paired uncertainty and retrained models.

## R2-R7 Reviewer 2 Results

> The finding that EDA- and SpO₂-derived features did not enter the consensus feature sets should be interpreted cautiously. The absence of these features from the selected sets does not necessarily demonstrate that these modalities lack physiological relevance to stress classification, particularly given the feature-selection procedure and the characteristics of the dataset.

**Work packages:** WP4, WP7.

**Planned response and action:** Interpret EDA/SpO2 nonselection in light of preprocessing, redundancy and competition for k slots.

**Evidence required to close:** Nonselection is never used as proof of physiological irrelevance.

## R2-R8 Reviewer 2 Results

> The authors should investigate whether the observed classification performance is sensitive to the fixed task order. This analysis would help determine whether the reported results may be influenced by temporal effects, such as fatigue, habituation, anticipation, or carryover between conditions.

**Work packages:** WP5.

**Planned response and action:** Describe repeated-rest/order sensitivities where feasible and explain non-identifiability of task and order.

**Evidence required to close:** No claim that row shuffling or elapsed-time adjustment removes design confounding.

## R2-R9 Reviewer 2 Results

> The Results section should clearly distinguish between directly observed findings and mechanistic interpretations. Explanations concerning why particular modalities or features contributed to classification should be presented as interpretations unless they are directly supported by the experimental data.

**Work packages:** WP7.

**Planned response and action:** Keep measured scores, counts and selected features in Results; move untested physiological mechanisms to Discussion.

**Evidence required to close:** Every explanatory statement is labelled as observation, tested result or interpretation.

## R2-R10 Reviewer 2 Results

> The authors should report whether the observed decline in classification performance at longer observation windows is statistically reliable. Where appropriate, the authors should also investigate and discuss potential explanations for this pattern, such as changes in signal quality, within-window variability, physiological adaptation, or the inclusion of less informative data over longer observation periods.

**Work packages:** WP3, WP4, WP6.

**Planned response and action:** Test direct decline contrasts and examine phase, quality and estimator sensitivities where available.

**Evidence required to close:** Decline claims have relevant paired evidence; potential mechanisms are not asserted as causes.

## R2-D1 Reviewer 2 Discussion

> The authors should expand the discussion of the extent to which the study measures stress versus task identity. The strong performance of accelerometer-derived features suggests that movement, posture, or behavioural context may be sufficient to distinguish the experimental conditions, without necessarily demonstrating discrimination based on stress-related physiological responses.

**Work packages:** WP1, WP3, WP7.

**Planned response and action:** Make task-context discrimination the central interpretation and discuss physiological-label limits.

**Evidence required to close:** Discussion distinguishes behavioural separability from independent stress detection.

## R2-D2 Reviewer 2 Discussion

> The finding that an accelerometer-only Random Forest model achieves performance comparable to the full-feature pipeline warrants further discussion. The authors should clarify its practical and scientific implications, particularly regarding the incremental value of incorporating physiological modalities into the proposed stress-classification framework.

**Work packages:** WP3, WP6.

**Planned response and action:** Quantify physiological incremental value relative to ACC-only and restrict equality claims to the observed setting.

**Evidence required to close:** RF/E2 score agreement verified; prediction identity and population equivalence not assumed.

## R2-D3 Reviewer 2 Discussion

> The authors should avoid interpreting the dominance of accelerometer-derived features as evidence that physiological modalities are unnecessary for stress monitoring more generally. The findings are specific to the experimental conditions, sensor configuration, preprocessing pipeline, and classification task investigated in this study.

**Work packages:** WP7.

**Planned response and action:** Limit modality conclusions to this dataset, devices, preprocessing and task labels.

**Evidence required to close:** No general recommendation that physiological sensors are unnecessary.

## R2-D4 Reviewer 2 Discussion

> The perfect recall observed for the Emotional Stress condition should be interpreted within the context of the specific experimental stimulus used to induce this condition. The authors should discuss whether the observed performance may reflect characteristics of the particular stimulus or task rather than a general ability to detect emotional stress.

**Work packages:** WP0, WP7.

**Planned response and action:** Verify anticipation versus film exposure in the analysed Emotional interval and discuss stimulus specificity.

**Evidence required to close:** Perfect recall is tied to the actual stimulus/subphase and its limited support.

## R2-D5 Reviewer 2 Discussion

> The authors should discuss the implications of the relatively small, sex-imbalanced, and healthy participant sample in greater depth. In particular, the potential impact of these characteristics on the generalisability of the findings to broader and more diverse populations should be acknowledged.

**Work packages:** WP6, WP7.

**Planned response and action:** Discuss precision and transportability limits of the small, sex-imbalanced healthy cohort.

**Evidence required to close:** No powered sex-specific, clinical or population-wide conclusion.

## R2-D6 Reviewer 2 Discussion

> The Discussion should address the potential impact of the 1 Hz EDA preprocessing and wrist-based sensor placement on the findings related to this modality. The absence of EDA-derived features from the consensus feature sets may partly reflect the experimental and preprocessing pipeline rather than indicating that EDA does not contain useful information for stress classification.

**Work packages:** WP4, WP7.

**Planned response and action:** Discuss EDA sampling and wrist placement with estimator and modality sensitivity findings.

**Evidence required to close:** Modality nonselection is interpreted within the actual sensing/processing conditions.

## R2-D7 Reviewer 2 Discussion

> The authors should clarify whether the proposed one-minute observation window is intended as a fixed recommendation or as a candidate operating point that requires further validation in independent datasets and under real-time conditions.

**Work packages:** WP1, WP6.

**Planned response and action:** Present one minute as a candidate operating point unless formal sufficiency is justified.

**Evidence required to close:** Need for independent, activity-aware and streaming validation is explicit.

## R2-D8 Reviewer 2 Discussion

> The authors should discuss the potential consequences of false-positive and false-negative classifications in practical stress-monitoring applications. The relative implications of these errors may depend on the intended application and should be considered when discussing the practical relevance of the proposed approach.

**Work packages:** WP6, WP7.

**Planned response and action:** Discuss application-dependent costs of false class assignments, avoiding unmeasured clinical alarm rates.

**Evidence required to close:** Practical discussion distinguishes multiclass errors from binary stress detection.

## R2-D9 Reviewer 2 Discussion

> The manuscript would benefit from a clearer discussion of how future studies could control for activity context. Possible approaches include matched-activity experimental designs, activity-aware classification models, inclusion of posture and movement as covariates, or evaluation of stress-inducing tasks performed under comparable motor conditions.

**Work packages:** WP3, WP5, WP7.

**Planned response and action:** Propose matched activity, counterbalancing, activity-aware models and independent validation for future data.

**Evidence required to close:** Feasible present sensitivities separated from design improvements requiring new data.

## R2-D10 Reviewer 2 Discussion

> The Discussion should avoid overstating the generalisability of the reported macro-F1 values. The authors should make clear that these performance measures reflect the specific dataset, experimental protocol, participant population, sensor configuration, and evaluation framework used in the present study.

**Work packages:** WP1, WP7.

**Planned response and action:** Bound every macro-F1 claim to the present cohort, protocol, sensors and evaluation.

**Evidence required to close:** Abstract, Discussion and Conclusion use consistent limits.

## R2-C1 Reviewer 2 Conclusion

> Please ensure that the Conclusion does not imply that one minute is a universally sufficient duration for stress classification. This finding should be framed as specific to the dataset and experimental protocol investigated in the present study, with further validation required before broader recommendations can be made.

**Work packages:** WP1, WP6, WP7.

**Planned response and action:** Remove universal temporal sufficiency language and state dataset-specific evidence and validation needs.

**Evidence required to close:** Conclusion accurately reflects corrected duration comparisons.

## R2-C2 Reviewer 2 Conclusion

> The statement that the accelerometer-only Random Forest pipeline reproduced the performance of the full-feature pipeline is potentially valuable; however, the Conclusion should clarify that this equivalence was observed in the three-class classification setting and under the experimental conditions investigated in this study.

**Work packages:** WP3, WP6, WP7.

**Planned response and action:** If it survives, state that RF in E2 had the same observed Full and ACC-only participant scores.

**Evidence required to close:** No extension to E1, all models, identical predictions or general equivalence.

## R2-C3 Reviewer 2 Conclusion

> The Conclusion could be made more concise by reducing repetition of findings and interpretations that have already been discussed in the Results and Discussion sections.

**Work packages:** WP7.

**Planned response and action:** Condense to duration findings, movement dependence and essential boundary conditions.

**Evidence required to close:** Concise Conclusion without repeating the full Results and Discussion.

## Source

[Complete reviewer comments](</Users/shivangayathri/Work/Stress Analysis/06_legacy/Paper1_original/ReviewerComments/Stress_Paper_Complete_Reviewer_Comments.docx>). Original source text is preserved above; proposed actions are author planning notes.
