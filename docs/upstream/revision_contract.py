"""Frozen-contract validation and identity; no classification or reporting imports."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
from itertools import product

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / 'ReviewerComments/STAGE1_EXECUTION_MANIFEST.json'
FROZEN_DIGEST = 'd788844bc9ecaae21eda3bbb3183bf801d80e4b5766b3b4ca62e96658dd1e694'
SOURCE_FILES = ('core_pipeline.py', 'revision_contract.py', 'run_revision_grid.py',
                'verify_revision_grid.py', 'revision_python.sh', 'requirements-revision.lock')
THREAD_KEYS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
STAGE2_ARMS = {'main', 'acc_simple', 'reference'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized(value):
    """JSON-safe estimator defaults, including the contract's explicit NaN marker."""
    if isinstance(value, float) and not math.isfinite(value):
        return {'special_float': str(value)}
    if isinstance(value, dict):
        return {str(k): normalized(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalized(v) for v in value]
    if isinstance(value, np.generic):
        return normalized(value.item())
    return value


def canonical(value):
    return json.dumps(normalized(value), sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode()


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def digest(path):
    with Path(path).open('rb') as stream:
        result = hashlib.file_digest(stream, 'sha256')
    return result.hexdigest()


def read_json(path):
    def invalid(token):
        raise ValueError(f'Nonstandard JSON constant: {token}')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), parse_constant=invalid, object_pairs_hook=unique)


def write_json(path, value):
    """Atomic metadata publication; completed artifacts are never overwritten."""
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('x') as stream:
        json.dump(normalized(value), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    temp.replace(path)


def load_contract():
    value = read_json(CONTRACT)
    payload = {k: v for k, v in value.items() if k != 'freeze_sha256'}
    require(value['freeze_sha256'] == FROZEN_DIGEST == fingerprint(payload),
            'Frozen contract digest mismatch; an explicit amendment is required.')
    require(value['project_root'] == str(ROOT), 'Contract project root mismatch.')
    for path, expected in value['document_hashes'].items():
        require(digest(path) == expected, f'Frozen document changed: {path}')
    return value


def stage2_configurations(contract):
    configs = [c for c in contract['configurations'] if c['stage'] == 2]
    expected = set()
    for experiment, window in product(('E1', 'E2'), contract['windows_seconds']):
        for group, model in product(('Full', 'No-ACC', 'ACC-only'),
                                    ('logreg', 'rf', 'svm', 'xgb')):
            expected.add(('main', experiment, window, group, model))
        expected.add(('acc_simple', experiment, window, 'ACC-simple', 'rf'))
        expected.add(('reference', experiment, window, 'Full', 'dummy'))
    actual = [(c['arm'], c['experiment'], c['window'], c['feature_group'], c['model'])
              for c in configs]
    require(len(configs) == len(expected) == 168 and set(actual) == expected,
            'Stage 2 inventory is incomplete or contains additional experiments.')
    require(len({c['configuration_id'] for c in configs}) == 168, 'Duplicate configuration IDs.')
    require(sum(c['expected_prediction_rows'] for c in configs) == 11760,
            'Stage 2 prediction inventory mismatch.')
    return configs


def load_input(contract, window):
    record = contract['inputs'][window]
    require(digest(record['path']) == record['sha256'], f'Input hash mismatch: {window}')
    frame = pd.read_csv(record['path'])
    require(frame.columns.tolist() == ['Subject', 'Stress Stage'] +
            contract['input_ordered_feature_names'], f'Ordered feature schema mismatch: {window}')
    require(frame[['Subject', 'Stress Stage']].values.tolist() == record['keys'],
            f'Participant/stage order mismatch: {window}')
    require(not frame.duplicated(['Subject', 'Stress Stage']).any(), 'Duplicate input keys.')
    require(np.isfinite(frame.iloc[:, 2:].to_numpy(dtype=float)).all(), 'Nonfinite input.')
    require(frame.shape == (record['rows'], record['features'] + 2),
            'Input dimensions differ from the contract.')
    return frame


def experiment_frame(contract, config, full_frame):
    mapping = contract['class_mapping'][config['experiment']]
    mask = full_frame['Stress Stage'].isin(mapping['source_codes'])
    original_rows = full_frame.index[mask].to_numpy()
    frame = full_frame.loc[mask, ['Subject', 'Stress Stage'] +
                           contract['feature_groups'][config['feature_group']]].reset_index(drop=True)
    return frame, original_rows


def split_records(frame, n_splits=5):
    """Derive row membership without fitting any estimator."""
    groups = frame.Subject.to_numpy()
    records = []
    for fold, (train, test) in enumerate(LeaveOneGroupOut().split(frame, groups=groups), 1):
        item = {'fold': fold, 'heldout_subject': int(groups[test][0]),
                'train_subjects': sorted(set(groups[train].tolist())),
                'test_row_ids': test.tolist(), 'inner': []}
        for split, (it, iv) in enumerate(GroupKFold(n_splits).split(frame.iloc[train],
                                       groups=groups[train]), 1):
            item['inner'].append({'split': split,
                'train_subjects': sorted(set(groups[train[it]].tolist())),
                'validation_subjects': sorted(set(groups[train[iv]].tolist()))})
        records.append(item)
    return records


def runtime_snapshot(contract):
    # Importing the registry instantiates estimators but never fits them.
    import core_pipeline as core
    packages = {}
    for entry in contract['software']['lock_contents']:
        package, expected = entry.split('==')
        actual = importlib.metadata.version(package)
        require(actual == expected, f'Dependency mismatch: {package} {actual} != {expected}')
        packages[package] = actual
    require(platform.python_version() == '3.12.5', 'Python version differs from frozen environment.')
    require(core.PARAM_GRIDS == contract['hyperparameter_grids'], 'Classifier grids changed.')
    params = normalized({name: model.get_params() for name, model in core.BASE_MODELS.items()})
    require(params == contract['estimator_parameter_snapshot'], 'Estimator defaults/settings changed.')
    require(all(os.environ.get(key) == '1' for key in THREAD_KEYS),
            'Use revision_python.sh: numerical thread environment must equal one.')
    sources = {name: digest(ROOT / name) for name in SOURCE_FILES}
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': packages, 'estimator_parameters': params, 'sources_sha256': sources,
            'threads': {key: os.environ[key] for key in THREAD_KEYS},
            'DYLD_LIBRARY_PATH': os.environ.get('DYLD_LIBRARY_PATH'),
            'search_jobs': 2, 'parallel_backend': 'threading'}


def protected_hashes(contract):
    # Only the explicitly authorised nested engine is modified. Historical
    # outputs, pilot artifacts, all inputs and frozen documents stay immutable.
    hashes = dict(contract['stage1_preexisting_file_hashes'])
    hashes.pop('core_pipeline.py')
    for path in contract['document_hashes']:
        hashes[str(Path(path).relative_to(ROOT))] = digest(path)
    hashes[str(CONTRACT.relative_to(ROOT))] = digest(CONTRACT)
    for relative, expected in hashes.items():
        require(digest(ROOT / relative) == expected, f'Protected historical file changed: {relative}')
    return hashes


def snapshot_hashes():
    files = [CONTRACT, *(ROOT / 'ReviewerComments' / name for name in
             ('STAGE1_ANALYSIS_SPECIFICATION.md', 'STAGE1_IMPLEMENTATION_READINESS.md')),
             *(ROOT / name for name in SOURCE_FILES)]
    return {'snapshot/' + path.name: digest(path) for path in files}


def preflight():
    contract = load_contract()
    configs = stage2_configurations(contract)
    frames = {window: load_input(contract, window) for window in contract['windows_seconds']}
    for config in configs:
        columns = contract['feature_groups'][config['feature_group']]
        require(len(columns) == config['candidate_features'], 'Candidate count mismatch.')
        require(columns == [c for c in contract['input_ordered_feature_names'] if c in columns],
                'Feature group order or membership mismatch.')
        require(config['input_sha256'] == contract['inputs'][config['window']]['sha256'] and
                config['input_path'] == contract['inputs'][config['window']]['path'],
                'Configuration/input identity mismatch.')
        frame, _ = experiment_frame(contract, config, frames[config['window']])
        require(len(frame) == config['expected_prediction_rows'], 'Experiment row count mismatch.')
        require(split_records(frame) == contract['splits'][config['experiment']],
                'Generated splits differ from frozen participant membership.')
    runtime = runtime_snapshot(contract)
    protected = protected_hashes(contract)
    return contract, runtime, protected, {'decision': 'GO', 'scope': 'Stage 2 launch readiness only',
        'contract_id': contract['contract_id'], 'contract_digest': contract['freeze_sha256'],
        'stage2_configurations': len(configs), 'model_outer_folds': 3360,
        'expected_prediction_rows': 11760, 'classification_executed': False,
        'checks': ['frozen contract and document digests', 'six input hashes, schema and keys',
                   'exact 144+12+12 Stage 2 inventory', 'every matched participant split',
                   'grids, estimator defaults, dependency versions and thread settings',
                   'historical file preservation'],
        'runtime': runtime, 'protected_file_hashes': protected}


def configuration_identity(contract, config, runtime):
    return {'contract_digest': contract['freeze_sha256'], 'configuration': config,
            'input_sha256': contract['inputs'][config['window']]['sha256'],
            'ordered_features': contract['feature_groups'][config['feature_group']],
            'class_mapping': contract['class_mapping'][config['experiment']],
            'input_keys': contract['inputs'][config['window']]['keys'],
            'splits': contract['splits'][config['experiment']],
            'preprocessing': contract['preprocessing'], 'tuning': contract['tuning'],
            'grids': contract['hyperparameter_grids'], 'seeds': contract['seeds'],
            'metrics': contract['metrics'], 'runtime': runtime}
