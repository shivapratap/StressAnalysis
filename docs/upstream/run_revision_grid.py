#!/usr/bin/env python3
"""Manifest-driven Stage 2 runner. Default: preflight only; --execute is explicit.

No historical report imports or legacy caches. Each model configuration is
completed and independently verified before becoming eligible for resume.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from core_pipeline import run_loso_experiment
from revision_contract import (ROOT, CONTRACT, SOURCE_FILES, canonical, configuration_identity,
    digest, experiment_frame, fingerprint, load_input, preflight, read_json, require,
    snapshot_hashes, stage2_configurations, write_json)

DATA_FILES = ('predictions.csv', 'subject_scores.csv', 'summary.csv', 'confusion_counts.csv',
              'participant_confusion_counts.csv', 'class_metrics.csv', 'selected_features.csv',
              'inner_selected_features.csv', 'inner_split_membership.csv', 'outer_split_membership.csv',
              'tuning_results.csv', 'best_parameters.csv', 'feature_importances_by_model.csv',
              'raw_results.joblib', 'warnings.json')


def metadata(contract, config, run_id):
    group = config['feature_group']
    return {'contract_id': contract['contract_id'], 'run_id': run_id,
            'configuration_id': config['configuration_id'], 'experiment': config['experiment'],
            'window': config['window'], 'duration_seconds': contract['windows_seconds'][config['window']],
            'arm': config['arm'], 'feature_group': group, 'model': config['model']}


def export_result(result, folder, contract, config, run_id, frame, original_rows):
    """Write portable ledgers with durable keys; serialized objects are archival only."""
    meta = metadata(contract, config, run_id)
    codes = contract['class_mapping'][config['experiment']]['source_codes']
    labels = contract['class_mapping'][config['experiment']]['labels']
    def save(name, data):
        table = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        for key, value in meta.items():
            table[key] = value
        table.to_csv(folder / name, index=False)
    best = []
    tuning = result.tuning_df.copy()
    for fold, rows in tuning.groupby('fold', sort=True):
        first = rows.iloc[0]
        best.append({'fold': int(fold), 'heldout_subject': int(first.heldout_subject),
                     'best_params': json.dumps(first.best_params, sort_keys=True),
                     'best_inner_score': first.best_inner_score,
                     'tuned': bool(first.tuned)})
    best = pd.DataFrame(best)
    for column in ('params', 'best_params'):
        tuning[column] = tuning[column].map(lambda value: json.dumps(value, sort_keys=True))
    save('tuning_results.csv', tuning)
    save('best_parameters.csv', best)
    pred = result.predictions_df.copy()
    pred['original_row'] = original_rows[pred.row_id.to_numpy(dtype=int)]
    pred['source_stage_code'] = pred.true_code
    pred['selected_features'] = pred.fold.map(result.fold_feature_df.groupby('fold').feature.apply(
        lambda names: json.dumps(names.tolist())))
    pred['best_params'] = pred.fold.map(best.set_index('fold').best_params)
    save('predictions.csv', pred)
    subjects, participants_confusion, confusion = [], [], np.zeros((len(codes), len(codes)), dtype=int)
    for subject, cases in pred.groupby('subject', sort=True):
        cm = confusion_matrix(cases.true_code, cases.predicted_code, labels=codes)
        confusion += cm
        subjects.append({'subject': subject, 'fold': int(cases.fold.iloc[0]),
            'f1': f1_score(cases.true_code, cases.predicted_code, labels=codes, average='macro', zero_division=0),
            'acc': float(np.trace(cm) / cm.sum()), 'errors': int(cm.sum() - np.trace(cm)),
            'support': len(cases)})
        participants_confusion += [{'subject': subject, 'true_code': t, 'predicted_code': p,
                                  'count': int(cm[i, j])}
                                 for i, t in enumerate(codes) for j, p in enumerate(codes)]
    save('participant_confusion_counts.csv', participants_confusion)
    save('confusion_counts.csv', [{'true_code': t, 'predicted_code': p, 'count': int(confusion[i, j])}
                                 for i, t in enumerate(codes) for j, p in enumerate(codes)])
    precision, recall, class_f1, support = precision_recall_fscore_support(
        pred.true_code, pred.predicted_code, labels=codes, zero_division=0)
    save('class_metrics.csv', [{'source_stage_code': code, 'class_label': labels[i],
        'precision': precision[i], 'recall': recall[i], 'f1': class_f1[i], 'support': int(support[i])}
        for i, code in enumerate(codes)])
    subjects = pd.DataFrame(subjects)
    values = subjects.f1.to_numpy()
    boot = np.random.default_rng(0).choice(values, size=(1000, len(values)), replace=True).mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5], method='linear')
    save('subject_scores.csv', subjects)
    save('summary.csv', [{'f1_mean': values.mean(), 'f1_sd': values.std(ddof=1),
        'f1_min': values.min(), 'f1_max': values.max(), 'nonperfect_participants': int((values < 1).sum()),
        'f1_ci_low': low, 'f1_ci_high': high, 'total_errors': int(subjects.errors.sum()),
        'errors_mean': subjects.errors.mean(), 'errors_sd': subjects.errors.std(ddof=1),
        'errors_min': int(subjects.errors.min()), 'errors_max': int(subjects.errors.max()),
        'participants_with_errors': int((subjects.errors > 0).sum()),
        'pooled_macro_f1': float(class_f1.mean())}])
    save('selected_features.csv', result.fold_feature_df)
    save('inner_selected_features.csv', result.inner_feature_df)
    membership = result.inner_cv_df.copy()
    membership['original_row'] = original_rows[membership.row_id.to_numpy(dtype=int)]
    membership['source_stage_code'] = frame['Stress Stage'].iloc[membership.row_id].to_numpy()
    save('inner_split_membership.csv', membership)
    outer = []
    for split in contract['splits'][config['experiment']]:
        for row_id, row in frame.iterrows():
            outer.append({'fold': split['fold'], 'heldout_subject': split['heldout_subject'],
                'role': 'test' if row.Subject == split['heldout_subject'] else 'train',
                'row_id': row_id, 'original_row': int(original_rows[row_id]),
                'subject': int(row.Subject), 'source_stage_code': int(row['Stress Stage'])})
    save('outer_split_membership.csv', outer)
    save('feature_importances_by_model.csv', result.importance_by_model_df)
    joblib.dump(result, folder / 'raw_results.joblib')


def execute_configuration(folder, contract, config, runtime, run_id):
    """Fresh configuration only. Caller verifies before accepting a cache hit."""
    folder.mkdir(exist_ok=False)
    identity = configuration_identity(contract, config, runtime)
    record = {'status': 'running', 'run_id': run_id, 'identity': identity,
              'fingerprint': fingerprint(identity), 'configuration_id': config['configuration_id']}
    write_json(folder / 'configuration.json', record)
    try:
        full = load_input(contract, config['window'])
        frame, original_rows = experiment_frame(contract, config, full)
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter('always')
            with joblib.parallel_config(backend='threading'):
                result = run_loso_experiment(frame, k=10, corr_threshold=0.95, tune=True,
                    models=[config['model']], n_inner_splits=5, n_jobs=2,
                    class_labels=contract['class_mapping'][config['experiment']]['labels'],
                    label=f'{run_id} / {config["configuration_id"]}', capture_inner_features=True)
        export_result(result, folder, contract, config, run_id, frame, original_rows)
        write_json(folder / 'warnings.json', [{'category': x.category.__name__, 'message': str(x.message)}
                                            for x in observed])
        record['outputs_sha256'] = {name: digest(folder / name) for name in DATA_FILES}
        record['status'] = 'awaiting_independent_verification'
        write_json(folder / 'configuration.json', record)
        from verify_revision_grid import verify_configuration
        verification = verify_configuration(folder, contract, config, runtime, run_id,
                                             require_complete=False)
        write_json(folder / 'verification.json', verification)
        record['verification_sha256'] = digest(folder / 'verification.json')
        record['status'] = 'complete'
        write_json(folder / 'configuration.json', record)
    except Exception as exc:
        record['status'] = 'failed'
        record['error'] = f'{type(exc).__name__}: {exc}'
        write_json(folder / 'configuration.json', record)
        raise
    return record


def archive_contract(folder):
    snapshots = folder / 'snapshot'
    snapshots.mkdir()
    for file in (CONTRACT, *(ROOT / 'ReviewerComments' / name for name in
                 ('STAGE1_ANALYSIS_SPECIFICATION.md', 'STAGE1_IMPLEMENTATION_READINESS.md')),
                 *(ROOT / name for name in SOURCE_FILES)):
        shutil.copyfile(file, snapshots / file.name)
    return {str(p.relative_to(folder)): digest(p) for p in sorted(snapshots.iterdir())}


def run_grid(output=None, resume=None):
    contract, runtime, protected, report = preflight()
    from verify_revision_grid import verify_configuration, verify_run
    configs = stage2_configurations(contract)
    if resume is not None:
        folder = Path(resume).resolve()
        require(folder.parent == ROOT / 'results_revision' and folder.name.startswith('stage2_contract_v1_'),
                'Resume must target an identified revision grid directory.')
        record = read_json(folder / 'manifest.json')
        require(record['contract_digest'] == contract['freeze_sha256'] and record['runtime'] == runtime,
                'Resume identity mismatch: contract/code/environment changed.')
        require(record['protected_file_hashes'] == protected, 'Resume protected inventory mismatch.')
        require(record['configuration_ids'] == [c['configuration_id'] for c in configs],
                'Resume configuration inventory mismatch.')
        require(record['run_id'] == folder.name, 'Run ID mismatch.')
        require(record['snapshot_sha256'] == snapshot_hashes(), 'Resume snapshot inventory mismatch.')
        for name, expected in record['snapshot_sha256'].items():
            require(digest(folder / name) == expected, 'Run snapshot changed.')
        allowed = {'manifest.json', 'snapshot', 'verification.json'} | set(record['configuration_ids'])
        require({p.name for p in folder.iterdir()} <= allowed, 'Unexpected run contents.')
        if record['status'] == 'complete':
            return verify_run(folder, contract, runtime)
        require(record['status'] in ('running', 'failed'), 'Unsupported resume status.')
    else:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        folder = (Path(output) if output else ROOT / 'results_revision' /
                  f'stage2_contract_v1_{stamp}').resolve()
        require(folder.parent == ROOT / 'results_revision' and folder.name.startswith('stage2_contract_v1_'),
                'Output must be a new stage2_contract_v1_* directory in results_revision.')
        folder.mkdir(exist_ok=False)
        record = {'status': 'running', 'run_id': folder.name,
            'contract_digest': contract['freeze_sha256'], 'runtime': runtime,
            'protected_file_hashes': protected, 'preflight': report,
            'configuration_ids': [c['configuration_id'] for c in configs],
            'snapshot_sha256': archive_contract(folder)}
        write_json(folder / 'manifest.json', record)
    try:
        record['status'] = 'running'
        write_json(folder / 'manifest.json', record)
        for config in configs:
            target = folder / config['configuration_id']
            if target.exists():
                # CSV verification plus every output hash, never joblib.load.
                verify_configuration(target, contract, config, runtime, record['run_id'])
            else:
                execute_configuration(target, contract, config, runtime, record['run_id'])
        result = verify_run(folder, contract, runtime, require_complete=False)
        write_json(folder / 'verification.json', result)
        record['verification_sha256'] = digest(folder / 'verification.json')
        record['status'] = 'complete'
        write_json(folder / 'manifest.json', record)
        return result
    except Exception as exc:
        record['status'] = 'failed'
        record['error'] = f'{type(exc).__name__}: {exc}'
        write_json(folder / 'manifest.json', record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='Explicitly launch all Stage 2 configurations.')
    mode.add_argument('--resume', type=Path, help='Verify and reuse only complete matching configuration ledgers.')
    mode.add_argument('--preflight', action='store_true', help='Validate contract only (the default).')
    parser.add_argument('--output', type=Path, help='New Stage 2 output directory; requires --execute.')
    parser.add_argument('--report', type=Path, help='Write a new preflight report; never overwrite.')
    args = parser.parse_args()
    if args.output and not args.execute:
        parser.error('--output requires --execute')
    if args.report and (args.execute or args.resume):
        parser.error('--report applies only to preflight')
    if args.execute or args.resume:
        result = run_grid(args.output, args.resume)
    else:
        result = preflight()[3]
        if args.report:
            require(not args.report.exists(), 'Preflight report exists; refusing overwrite.')
            require(args.report.resolve().is_relative_to(ROOT / 'results_revision'),
                    'Preflight evidence belongs in results_revision.')
            write_json(args.report, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
