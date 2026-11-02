#!/usr/bin/env python3
"""Independent portable-output verification; never deserializes result objects.

Metrics are reconstructed directly from integer confusion counts. Selection
is reconstructed with sklearn primitives and a separately expressed Pearson
mask; this module never calls the nested engine or the runner's metric helpers.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler

from revision_contract import (ROOT, configuration_identity, digest, experiment_frame,
    fingerprint, load_input, preflight, protected_hashes, read_json, require,
    runtime_snapshot, snapshot_hashes, stage2_configurations)

EXPECTED_OUTPUTS = {'predictions.csv', 'subject_scores.csv', 'summary.csv', 'confusion_counts.csv',
    'participant_confusion_counts.csv', 'class_metrics.csv', 'selected_features.csv',
    'inner_selected_features.csv', 'inner_split_membership.csv', 'outer_split_membership.csv',
    'tuning_results.csv', 'best_parameters.csv', 'feature_importances_by_model.csv',
    'raw_results.joblib', 'warnings.json'}


def same_number(actual, expected, context):
    require(np.allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float),
                        atol=1e-12, rtol=1e-12, equal_nan=True), f'Numeric mismatch: {context}')


def metrics(counts):
    """Rows=true, columns=predicted; zero denominator contributes zero."""
    diagonal = counts.diagonal().astype(float)
    supports, predicted = counts.sum(axis=1), counts.sum(axis=0)
    precision = np.divide(diagonal, predicted, out=np.zeros_like(diagonal), where=predicted != 0)
    recall = np.divide(diagonal, supports, out=np.zeros_like(diagonal), where=supports != 0)
    f1 = np.divide(2 * diagonal, supports + predicted, out=np.zeros_like(diagonal),
                   where=(supports + predicted) != 0)
    return precision, recall, f1, supports


def reconstruct_selection(frame):
    """Independent fit on a supplied training subset only; no classifiers."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        values = StandardScaler().fit_transform(frame.to_numpy(dtype=float))
        variance = VarianceThreshold(0.0)
        reduced = variance.fit_transform(values)
        names = frame.columns.to_numpy()[variance.get_support()]
        varying_count = len(names)
        if len(names) > 1:
            corr = np.nan_to_num(np.abs(np.corrcoef(reduced, rowvar=False)),
                                 nan=0.0, posinf=1.0, neginf=1.0)
            keep = np.array([not np.any(corr[:j, j] > 0.95) for j in range(len(names))])
        else:
            keep = np.ones(len(names), dtype=bool)
        names, reduced = names[keep], reduced[:, keep]
    return names, reduced, varying_count


def expected_features(frame, rows):
    features = frame.drop(columns=['Subject', 'Stress Stage']).iloc[rows]
    names, values, varying = reconstruct_selection(features)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        selector = SelectKBest(f_classif, k=min(10, len(names)))
        selector.fit(values, frame['Stress Stage'].iloc[rows])
    return names[selector.get_support()].tolist(), varying, len(names)


def check_table_keys(actual, expected, columns, description):
    require(not actual.duplicated(columns).any(), f'Duplicate {description} keys.')
    require(set(map(tuple, actual[columns].values.tolist())) ==
            set(map(tuple, pd.DataFrame(expected)[columns].values.tolist())),
            f'{description} membership mismatch.')


def verify_configuration(folder, contract, config, runtime, run_id, require_complete=True):
    folder = Path(folder)
    record = read_json(folder / 'configuration.json')
    require(record['status'] == ('complete' if require_complete else 'awaiting_independent_verification'),
            'Incomplete/failed configuration cannot be used as cache.')
    identity = configuration_identity(contract, config, runtime)
    require(record['identity'] == identity and record['fingerprint'] == fingerprint(identity),
            'Configuration fingerprint mismatch; cached result is incompatible.')
    require(record['run_id'] == run_id and record['configuration_id'] == config['configuration_id'],
            'Configuration/run identifier mismatch.')
    require(set(record['outputs_sha256']) == EXPECTED_OUTPUTS, 'Output inventory mismatch.')
    expected_names = EXPECTED_OUTPUTS | {'configuration.json'}
    if require_complete:
        expected_names |= {'verification.json'}
    require({p.name for p in folder.iterdir()} == expected_names, 'Unexpected/missing configuration files.')
    for name, expected in record['outputs_sha256'].items():
        require((folder / name).is_file() and not (folder / name).is_symlink(), 'Unsafe output path.')
        require(digest(folder / name) == expected, f'Output checksum mismatch: {name}')
    if require_complete:
        require(digest(folder / 'verification.json') == record['verification_sha256'],
                'Independent verification record changed.')
        prior = read_json(folder / 'verification.json')
        require(prior['status'] == 'pass' and prior['fingerprint'] == fingerprint(identity),
                'Invalid saved verification record.')
    tables = {name: pd.read_csv(folder / name, float_precision='round_trip')
              for name in EXPECTED_OUTPUTS if name.endswith('.csv')}
    expected_metadata = {'contract_id': contract['contract_id'], 'run_id': run_id,
        'configuration_id': config['configuration_id'], 'experiment': config['experiment'],
        'window': config['window'], 'duration_seconds': contract['windows_seconds'][config['window']],
        'arm': config['arm'], 'feature_group': config['feature_group'], 'model': config['model']}
    for name, table in tables.items():
        require(len(table) > 0, f'Empty required table: {name}')
        for key, expected in expected_metadata.items():
            require(key in table and table[key].eq(expected).all(), f'Metadata mismatch: {name}/{key}')
    full = load_input(contract, config['window'])
    frame, original_rows = experiment_frame(contract, config, full)
    mapping = contract['class_mapping'][config['experiment']]
    codes, labels = mapping['source_codes'], mapping['labels']
    pred = tables['predictions.csv']
    require(len(pred) == config['expected_prediction_rows'], 'Prediction count mismatch.')
    require(not pred.duplicated(['subject', 'true_code']).any() and not pred.row_id.duplicated().any(),
            'Duplicate prediction identity.')
    require(set(pred.row_id) == set(range(len(frame))), 'Missing/extra prediction rows.')
    require(set(pred.predicted_code) <= set(codes), 'Unknown predicted class.')
    for row in pred.itertuples():
        source = frame.iloc[row.row_id]
        require(row.subject == source.Subject and row.true_code == source['Stress Stage'] and
                row.source_stage_code == row.true_code and row.original_row == original_rows[row.row_id],
                'Prediction source identity mismatch.')
        require(row.true_label == labels[codes.index(row.true_code)] and
                row.predicted_label == labels[codes.index(row.predicted_code)], 'Class label mismatch.')
        require(row.correct == (row.true_code == row.predicted_code), 'Correctness flag mismatch.')
    require(sorted(pred.subject.unique()) == sorted(contract['participant_ids']), 'Participant set mismatch.')
    counts = np.zeros((len(codes), len(codes)), dtype=int)
    scores, participant_confusion = [], []
    for subject, cases in pred.groupby('subject', sort=True):
        require(sorted(cases.true_code) == sorted(codes), 'Class support mismatch within participant.')
        cm = np.zeros_like(counts)
        for row in cases.itertuples():
            cm[codes.index(row.true_code), codes.index(row.predicted_code)] += 1
        counts += cm
        f1 = metrics(cm)[2].mean()
        errors = int(cm.sum() - cm.trace())
        scores.append({'subject': subject, 'fold': int(cases.fold.iloc[0]), 'f1': f1,
                       'acc': cm.trace()/cm.sum(), 'errors': errors, 'support': int(cm.sum())})
        participant_confusion += [{'subject': subject, 'true_code': t, 'predicted_code': p,
                                   'count': int(cm[i, j])}
                                  for i, t in enumerate(codes) for j, p in enumerate(codes)]
    scores = pd.DataFrame(scores).sort_values('subject').reset_index(drop=True)
    saved_scores = tables['subject_scores.csv'].sort_values('subject').reset_index(drop=True)
    require(len(saved_scores) == len(scores), 'Subject score count mismatch.')
    same_number(saved_scores[scores.columns], scores, 'participant scores/errors')
    for name, expected, keys in [
        ('participant_confusion_counts.csv', participant_confusion, ['subject', 'true_code', 'predicted_code']),
        ('confusion_counts.csv', [{'true_code': t, 'predicted_code': p, 'count': int(counts[i,j])}
                                 for i,t in enumerate(codes) for j,p in enumerate(codes)],
                                ['true_code', 'predicted_code'])]:
        saved = tables[name]
        check_table_keys(saved, expected, keys, name)
        left = saved.set_index(keys)['count'].sort_index()
        right = pd.DataFrame(expected).set_index(keys)['count'].sort_index()
        same_number(left, right, name)
    precision, recall, class_f1, support = metrics(counts)
    class_saved = tables['class_metrics.csv'].set_index('source_stage_code')
    require(len(class_saved) == len(codes) and set(class_saved.index) == set(codes), 'Class metric support mismatch.')
    for i, code in enumerate(codes):
        saved = class_saved.loc[code]
        require(saved.class_label == labels[i], 'Class metric label mismatch.')
        same_number([saved.precision, saved.recall, saved.f1, saved.support],
                    [precision[i], recall[i], class_f1[i], support[i]], 'class metrics')
        require(support[i] == len(contract['participant_ids']), 'Class denominator mismatch.')
    values = scores.f1.to_numpy()
    # Same declared RNG/percentile definition, independently calculated from counts.
    indices = np.random.default_rng(0).integers(0, len(scores), size=(1000, len(scores)))
    interval = np.percentile(values[indices].mean(axis=1), [2.5, 97.5], method='linear')
    expected_summary = {'f1_mean': values.mean(), 'f1_sd': values.std(ddof=1),
        'f1_min': values.min(), 'f1_max': values.max(), 'nonperfect_participants': int((values < 1).sum()),
        'f1_ci_low': interval[0], 'f1_ci_high': interval[1], 'total_errors': int(scores.errors.sum()),
        'errors_mean': scores.errors.mean(), 'errors_sd': scores.errors.std(ddof=1),
        'errors_min': int(scores.errors.min()), 'errors_max': int(scores.errors.max()),
        'participants_with_errors': int((scores.errors > 0).sum()), 'pooled_macro_f1': class_f1.mean()}
    require(len(tables['summary.csv']) == 1, 'Summary row count mismatch.')
    for key, expected in expected_summary.items():
        same_number(tables['summary.csv'][key], expected, f'summary {key}')
    outer_expected, inner_expected = [], []
    outer_features = tables['selected_features.csv']
    inner_features = tables['inner_selected_features.csv']
    expected_outer_feature_keys, expected_inner_feature_keys = [], []
    tuning, best = tables['tuning_results.csv'], tables['best_parameters.csv']
    folds = contract['splits'][config['experiment']]
    require(set(pred.fold) == {s['fold'] for s in folds}, 'Outer fold inventory mismatch.')
    require(len(best) == len(folds) and not best.fold.duplicated().any(), 'Best parameter fold inventory mismatch.')
    require(set(tuning.fold) == set(best.fold) == {s['fold'] for s in folds}, 'Tuning fold inventory mismatch.')
    require(set(outer_features.fold) == set(inner_features.fold) == {s['fold'] for s in folds},
            'Feature fold inventory mismatch.')
    grid = contract['hyperparameter_grids'].get(config['model'])
    candidates = list(ParameterGrid({f'model__{k}': v for k,v in grid.items()})) if grid else [{}]
    for fold in folds:
        fid, heldout = fold['fold'], fold['heldout_subject']
        require(pred.loc[pred.fold == fid, 'subject'].eq(heldout).all() and
                set(pred.loc[pred.fold == fid, 'row_id']) == set(fold['test_row_ids']),
                'Outer test predictions do not match frozen split.')
        for row_id, row in frame.iterrows():
            outer_expected.append({'fold': fid, 'heldout_subject': heldout,
                'role': 'test' if row.Subject == heldout else 'train', 'row_id': row_id,
                'subject': int(row.Subject), 'original_row': int(original_rows[row_id]),
                'source_stage_code': int(row['Stress Stage'])})
        tr = np.flatnonzero(frame.Subject.isin(fold['train_subjects']))
        require(heldout not in fold['train_subjects'], 'Outer participant leakage.')
        chosen, varying, correlated = expected_features(frame, tr)
        selected = outer_features[outer_features.fold == fid]
        require(selected.feature.tolist() == chosen, 'Outer feature reconstruction mismatch.')
        expected_outer_feature_keys += [(fid, name) for name in chosen]
        for table in (selected,):
            require(table.heldout_subject.eq(heldout).all(), 'Feature heldout participant mismatch.')
            same_number(table.k_selected, len(chosen), 'outer feature cap')
            same_number(table.n_features_after_variance_filter, varying, 'outer variance count')
            same_number(table.n_features_after_correlation_filter, correlated, 'outer correlation count')
            same_number(table.correlation_threshold, .95, 'outer threshold')
        for split in fold['inner']:
            train_subjects, validation_subjects = set(split['train_subjects']), set(split['validation_subjects'])
            require(not train_subjects & validation_subjects and
                    train_subjects | validation_subjects == set(fold['train_subjects']),
                    'Inner participant leakage or omission.')
            for role, subjects in [('train', train_subjects), ('validation', validation_subjects)]:
                for row_id in np.flatnonzero(frame.Subject.isin(subjects)):
                    inner_expected.append({'fold': fid, 'heldout_subject': heldout,
                        'inner_split': split['split'], 'role': role, 'row_id': int(row_id),
                        'subject': int(frame.Subject.iloc[row_id]), 'original_row': int(original_rows[row_id]),
                        'source_stage_code': int(frame['Stress Stage'].iloc[row_id])})
            rows = np.flatnonzero(frame.Subject.isin(train_subjects))
            names, nvar, ncorr = expected_features(frame, rows)
            selected_inner = inner_features[(inner_features.fold == fid) &
                                           (inner_features.inner_split == split['split'])]
            require(selected_inner.feature.tolist() == names, 'Inner feature reconstruction mismatch.')
            require(selected_inner.heldout_subject.eq(heldout).all(), 'Inner feature heldout mismatch.')
            require(selected_inner.record_method.eq('inner_training_preprocessing_reconstruction').all()
                    and selected_inner.shared_across_candidates.eq(True).all(), 'Inner record provenance mismatch.')
            same_number(selected_inner.k_selected, len(names), 'inner feature cap')
            same_number(selected_inner.n_features_after_variance_filter, nvar, 'inner variance count')
            same_number(selected_inner.n_features_after_correlation_filter, ncorr, 'inner correlation count')
            expected_inner_feature_keys += [(fid, split['split'], name) for name in names]
        trials = tuning[tuning.fold == fid]
        require(len(trials) == len(candidates) and [json.loads(x) for x in trials.params] == candidates,
                'Tuning candidates/order differ from frozen grid.')
        require(trials.heldout_subject.eq(heldout).all(), 'Tuning heldout mismatch.')
        chosen_best = best[best.fold == fid].iloc[0]
        require(chosen_best.heldout_subject == heldout, 'Best-parameters heldout mismatch.')
        if grid:
            split_columns = [f'split{i}_test_score' for i in range(len(fold['inner']))]
            require(np.isfinite(trials[split_columns]).all().all(), 'Nonfinite inner score.')
            require(((trials[split_columns] >= 0) & (trials[split_columns] <= 1)).all().all(),
                    'Inner score outside macro-F1 bounds.')
            same_number(trials[split_columns].mean(axis=1), trials.mean_test_score, 'inner scoring objective')
            winner = int(np.argmax(trials.mean_test_score.to_numpy()))
            require(json.loads(chosen_best.best_params) == candidates[winner], 'Winning candidate/tie mismatch.')
            same_number(chosen_best.best_inner_score, trials.mean_test_score.iloc[winner], 'winning score')
            require(chosen_best.tuned == True and trials.tuned.eq(True).all(), 'Tuning flag mismatch.')
        else:
            require(json.loads(chosen_best.best_params) == {} and pd.isna(chosen_best.best_inner_score)
                    and chosen_best.tuned == False and trials.tuned.eq(False).all(), 'Baseline tuning mismatch.')
        require(all(json.loads(x) == json.loads(chosen_best.best_params) for x in trials.best_params),
                'Repeated best parameters disagree.')
        same_number(trials.best_inner_score, chosen_best.best_inner_score, 'repeated best score')
        fold_pred = pred[pred.fold == fid]
        require(all(json.loads(x) == chosen for x in fold_pred.selected_features),
                'Prediction-selected-feature link mismatch.')
        require(all(json.loads(x) == json.loads(chosen_best.best_params) for x in fold_pred.best_params),
                'Prediction-best-parameters link mismatch.')
    for name, expected, keys in [
        ('outer_split_membership.csv', outer_expected,
         ['fold', 'heldout_subject', 'role', 'row_id', 'subject', 'original_row', 'source_stage_code']),
        ('inner_split_membership.csv', inner_expected,
         ['fold', 'heldout_subject', 'inner_split', 'role', 'row_id', 'subject', 'original_row', 'source_stage_code'])]:
        check_table_keys(tables[name], expected, keys, name)
    require(not outer_features.duplicated(['fold', 'feature']).any() and
            set(zip(outer_features.fold, outer_features.feature)) == set(expected_outer_feature_keys),
            'Outer selected feature inventory mismatch.')
    require(not inner_features.duplicated(['fold', 'inner_split', 'feature']).any() and
            set(zip(inner_features.fold, inner_features.inner_split, inner_features.feature)) ==
            set(expected_inner_feature_keys), 'Inner selected feature inventory mismatch.')
    importance = tables['feature_importances_by_model.csv']
    require(not importance.duplicated(['fold', 'feature']).any() and
            set(zip(importance.fold, importance.feature)) == set(expected_outer_feature_keys),
            'Model importance feature inventory mismatch.')
    require(np.isfinite(importance.importance).all(), 'Nonfinite model importance.')
    emotional = pred[pred.true_code == 6]
    false_positive = int(((pred.true_code != 6) & (pred.predicted_code == 6)).sum())
    return {'status': 'pass', 'fingerprint': fingerprint(identity),
            'configuration_id': config['configuration_id'], 'run_id': run_id,
            'prediction_rows': len(pred), 'outer_folds': len(folds),
            'inner_selected_feature_records': len(inner_features),
            'emotional_correct': int((emotional.predicted_code == 6).sum()),
            'emotional_support': len(emotional), 'emotional_false_positive': false_positive,
            'independent_checks': ['output hashes and full fingerprint', 'durable participant/source-stage keys',
                'confusion-derived scores, errors and intervals', 'class support and Emotional denominators',
                'exact outer/inner split membership', 'independent training-only feature reconstruction',
                'candidate grid, mean inner objective, winner and prediction links'],
            'joblib_loaded': False}


def verify_run(folder, contract, runtime, require_complete=True):
    folder = Path(folder)
    manifest = read_json(folder / 'manifest.json')
    require(runtime == runtime_snapshot(contract), 'Runtime changed during execution/verification.')
    require(manifest['status'] == ('complete' if require_complete else 'running'), 'Run is not verifiable.')
    require(manifest['contract_digest'] == contract['freeze_sha256'] and manifest['runtime'] == runtime,
            'Run contract/code/environment mismatch.')
    require(manifest['run_id'] == folder.name, 'Run directory/identifier mismatch.')
    require(manifest['protected_file_hashes'] == protected_hashes(contract),
            'Protected historical inventory mismatch.')
    require(manifest['snapshot_sha256'] == snapshot_hashes(), 'Run snapshot inventory mismatch.')
    configs = stage2_configurations(contract)
    require(manifest['configuration_ids'] == [c['configuration_id'] for c in configs], 'Run inventory mismatch.')
    expected_names = {'manifest.json', 'snapshot'} | {c['configuration_id'] for c in configs}
    if require_complete:
        expected_names.add('verification.json')
        require(digest(folder / 'verification.json') == manifest['verification_sha256'],
                'Run verification checksum mismatch.')
    require({p.name for p in folder.iterdir()} == expected_names, 'Missing/extra run entries.')
    for path, expected in manifest['snapshot_sha256'].items():
        require(digest(folder / path) == expected, 'Archived contract/source snapshot changed.')
    for relative, expected in manifest['protected_file_hashes'].items():
        require(digest(ROOT / relative) == expected, f'Protected historical file changed: {relative}')
    checks = [verify_configuration(folder / c['configuration_id'], contract, c, runtime, manifest['run_id'])
              for c in configs]
    require(sum(x['prediction_rows'] for x in checks) == 11760, 'Run prediction total mismatch.')
    def ledger(group):
        config = next(c for c in configs if c['experiment'] == 'E2' and c['window'] == '1min'
                      and c['model'] == 'rf' and c['feature_group'] == group and c['arm'] == 'main')
        return pd.read_csv(folder / config['configuration_id'] / 'predictions.csv')
    left, right = ledger('Full'), ledger('ACC-only')
    agreement = left.merge(right, on=['subject', 'source_stage_code'], suffixes=('_full', '_acc'),
                           validate='one_to_one', how='outer', indicator=True)
    require(len(agreement) == 60 and agreement._merge.eq('both').all(), 'E2 RF agreement keys mismatch.')
    require(agreement.true_code_full.eq(agreement.true_code_acc).all(), 'E2 true codes disagree.')
    same = agreement.predicted_code_full.eq(agreement.predicted_code_acc)
    changed = agreement.loc[~same, ['subject', 'source_stage_code', 'predicted_code_full',
                                   'predicted_code_acc']].to_dict('records')
    participant_f1_equal = True
    participant_scores = []
    for subject in contract['participant_ids']:
        # Reconstruct both confusion vectors; equal predictions are not inferred from scores.
        def f1(rows):
            cm = np.zeros((3, 3), dtype=int)
            for row in rows[rows.subject == subject].itertuples():
                cm[[2,4,6].index(row.true_code), [2,4,6].index(row.predicted_code)] += 1
            return metrics(cm)[2].mean()
        full_score, acc_score = f1(left), f1(right)
        participant_scores.append({'subject': subject, 'Full_macro_f1': full_score,
                                   'ACC_only_macro_f1': acc_score})
        participant_f1_equal &= abs(full_score - acc_score) <= 1e-12
    def confusion(rows):
        cm = np.zeros((3, 3), dtype=int)
        for row in rows.itertuples():
            cm[[2,4,6].index(row.true_code), [2,4,6].index(row.predicted_code)] += 1
        return cm.tolist()
    return {'status': 'pass', 'run_id': manifest['run_id'], 'configurations': len(checks),
        'model_outer_folds': sum(c['outer_folds'] for c in checks),
        'prediction_rows': sum(c['prediction_rows'] for c in checks), 'configuration_checks': checks,
        'E2_RF_1min_agreement': {'matched_keys': 60, 'matching_predictions': int(same.sum()),
            'changed_cases': changed, 'participant_macro_f1_equal': bool(participant_f1_equal),
            'participant_scores': participant_scores, 'class_order': [2,4,6],
            'Full_confusion_counts': confusion(left), 'ACC_only_confusion_counts': confusion(right)},
        'protected_files_unchanged': True,
        'statistical_inference': 'not generated; frozen statistical implementation is a later gate'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    contract, runtime, _, _ = preflight()
    print(json.dumps(verify_run(args.run, contract, runtime), indent=2))


if __name__ == '__main__':
    main()
