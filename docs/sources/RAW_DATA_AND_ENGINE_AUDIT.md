# Raw data and feature engine source audit

Updated 1 November 2026 after the raw-data source and feature-engine repository were supplied. This audit updates the source-availability assumptions in `REVISION_PLAN.md`; it does not report a rerun of the paper's analyses.

**Author decision after this audit:** The historical extraction caller/version is unavailable. Use the existing 245-feature tables for the revision; do not regenerate features. Historical-reproduction steps below remain unresolved provenance questions, not prerequisites for the agreed modelling work. Timing-shift and native-rate EDA feature experiments will remain unperformed unless separately requested. Feature-family exclusion sensitivities can use the existing columns, but cannot verify the original numerical implementations.

## Raw data access is confirmed

The Non-EEG source is readable at [the raw-data folder](</Users/shivangayathri/Work/Stress Analysis/Raw Data/physionet-noneeg>).

- All 20 participants have both waveform records, both headers and a transition annotation file: 40 `.dat`, 40 `.hea` and 20 `.atr` files.
- All 103 entries in the local `SHA256SUMS.txt` match the supplied files. There are no missing entries or checksum mismatches. This establishes agreement with the supplied manifest, not an independent re-download comparison.
- Every waveform file has the byte length expected for its header's sample count, channel count and 16-bit format.
- The AccTempEDA records contain five channels at 8 Hz; SpO2HR contains two at 1 Hz. Header-derived recording durations differ by 6.125 seconds for every participant. This verifies the discrepancy but does not identify its position or cause.
- The annotation files are present. Task boundaries, anticipation intervals and sample-index conversion still need validation against an authoritative WFDB reader before they are used for revised feature extraction. An earlier local Study 2 parser uses a custom large-skip rule; monotonicity and in-bounds coordinates alone are insufficient evidence of exact annotation decoding.

Raw access is therefore no longer a blocker for investigating timing, onset boundaries, native-rate signals or signal quality. The remaining dependency is the study-specific extraction recipe and its numerical correspondence with the submitted CSVs.

## The feature engine is accessible and version identifiable

The supplied repository is [Amrita BioSignal Feature Engine](https://github.com/shivapratap/amrita-biosignal-feature-engine). The inspected `main` tree resolves to commit `4dc5025b265f300d7e3375118f7794bfb5fca711`.

The [repository documentation](https://github.com/shivapratap/amrita-biosignal-feature-engine/blob/4dc5025b265f300d7e3375118f7794bfb5fca711/README.md) describes an engine for pre-windowed one-dimensional signals. Filtering, resampling and segmentation are caller responsibilities. Consequently, the library itself does not specify the paper's complete preprocessing recipe.

The [current scalar registry](https://github.com/shivapratap/amrita-biosignal-feature-engine/blob/4dc5025b265f300d7e3375118f7794bfb5fca711/src/amrita_biosignal_feature_engine/feature_registry.py) differs from the submitted 35-feature-per-channel schema. For example, the paper tables contain scalar sample entropy, Shannon entropy, Renyi entropy, positive-to-negative ratios and eight `fd_*` descriptors. These are not interchangeable with the current registry's features; the engine exposes sample entropy as a structured profile. Matching the total number of features does not establish matching definitions.

The [entropy validation documentation](https://github.com/shivapratap/amrita-biosignal-feature-engine/blob/4dc5025b265f300d7e3375118f7794bfb5fca711/docs/entropy-validation.md) provides estimator definitions and numerical validation details useful for WP4. Its synthetic/reference validation does not establish that an estimator is reliable for these specific 30- or 60-sample physiological recordings.

## Existing local caller code is a different study configuration

Related scripts are readable under [the parent project's feature-code folder](</Users/shivangayathri/Work/Stress Analysis/02_code/features>).

- [Vendor source note](</Users/shivangayathri/Work/Stress Analysis/02_code/features/vendor/ABFE_SOURCE.md>) records the same engine commit, `4dc5025b265f300d7e3375118f7794bfb5fca711`.
- [Raw readers and slicing](</Users/shivangayathri/Work/Stress Analysis/02_code/features/preprocess_signals.py>) decode header gains/baselines and slice manifest-specified windows. The Non-EEG branch constructs acceleration magnitude and retains EDA, temperature and HR; it omits SpO2 and separate acceleration axes in that output.
- [Feature definitions](</Users/shivangayathri/Work/Stress Analysis/02_code/features/feature_definitions.py>) explicitly describe a Study 2 contract: 13 engine time-domain descriptors plus two caller-defined differences per signal, with two spectral descriptors for ACC magnitude and EDA. That is 64 features across four signal representations, rather than the submitted 245 features across seven channels. It uses finite samples and native sampling frequencies, rather than documenting the paper's common 1 Hz workflow.
- [Extraction orchestration](</Users/shivangayathri/Work/Stress Analysis/02_code/features/extract_features.py>) consumes fixed 60-second manifests for multiple datasets. It does not reproduce this paper's six expanding onset-window tables as written.

These sources can support the revision implementation, but their presence does not prove they generated the submitted paper's inputs. No parent-project scripts or raw files were changed or executed as a processing pipeline during this audit.

## Consequences for the revision plan

1. Mark raw-data discovery and basic file integrity as complete in WP0.
2. Pin the exact engine version and obtain or identify the caller script/notebook used for the submitted paper. The author has been asked whether that historical caller or version is available; its identity remains unresolved.
3. Build an explicit mapping from each submitted feature name to its historical definition, parameters and channel. Compare representative regenerated values with the supplied CSVs, allowing only documented differences in rounding and numerical precision.
4. Validate annotation decoding and modality time bases before extracting the six onset windows. Preserve the distinction between relative device shifts and common onset uncertainty.
5. If exact reconstruction is unavailable, retain the supplied CSVs as the submitted baseline and label the engine-based reconstruction as a revised analysis with documented feature/preprocessing changes. Do not describe it as an exact reproduction or silently substitute a different feature pool.
6. Proceed with fully nested modelling, cross-window sensor comparisons and revised paired statistics on the existing CSVs independently of resolving the raw extraction provenance. Raw-dependent timing and feature-validity analyses follow the validated extraction recipe.

No engine installation, feature regeneration, classification or timing sensitivity run has been performed in this audit.
