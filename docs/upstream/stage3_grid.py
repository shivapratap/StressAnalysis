#!/usr/bin/env python3
"""Stage 3 orchestration for the frozen contract: 64 Random Forest evaluations.

Additive module. It edits nothing that Stage 2 hashed into its run records and
reuses, unchanged, the Stage 2 nested engine, cell executor, per-cell independent
verifier, split generator, input loader and protected-file machinery.

Default mode is --preflight (no estimator is fitted). --execute launches all 64
cells into a NEW stage3_contract_v1_* run root and requires evidence that the
native Stage 2 verifier passed. There is no resume: a failed or partial run is
left untouched and a new run root must be used (fail closed).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import shutil

from revision_contract import (ROOT, CONTRACT, SOURCE_FILES, digest, experiment_frame, load_contract,
    load_input, protected_hashes, read_json, require, runtime_snapshot, split_records, write_json)

STAGE3_SOURCES = ('stage3_grid.py',)
RUN_PREFIX = 'stage3_contract_v1_'
STAGE2_PREFIX = 'stage2_contract_v1_'
RESTRICTED = ('restricted_Full', 'restricted_No-ACC', 'restricted_ACC-only')
OMISSIONS = ('No-HR', 'No-EDA', 'No-SpO2', 'No-ST')
SINGLES = ('HR-only', 'EDA-only', 'SpO2-only', 'ST-only')
# channel sets per feature group; ST is the Temp channel. ACC is three axes.
ALL_CHANNELS = ('Acc-1', 'Acc-2', 'Acc-3', 'EDA', 'HR', 'SpO2', 'Temp')
GROUP_CHANNELS = {
    'restricted_Full': ALL_CHANNELS, 'restricted_No-ACC': ('EDA', 'HR', 'SpO2', 'Temp'),
    'restricted_ACC-only': ('Acc-1', 'Acc-2', 'Acc-3'),
    'No-HR-SpO2': tuple(c for c in ALL_CHANNELS if c not in ('HR', 'SpO2')),
    'No-HR': tuple(c for c in ALL_CHANNELS if c != 'HR'), 'No-EDA': tuple(c for c in ALL_CHANNELS if c != 'EDA'),
    'No-SpO2': tuple(c for c in ALL_CHANNELS if c != 'SpO2'), 'No-ST': tuple(c for c in ALL_CHANNELS if c != 'Temp'),
    'HR-only': ('HR',), 'EDA-only': ('EDA',), 'SpO2-only': ('SpO2',), 'ST-only': ('Temp',)}
RESTRICTED_GROUPS = set(RESTRICTED)


def stage3_configurations(contract):
    """Exactly the 36 + 12 + 16 frozen Stage 3 evaluations, all Random Forest."""
    configs = [c for c in contract['configurations'] if c['stage'] == 3]
    expected = set()
    for experiment, window in product(('E1', 'E2'), contract['windows_seconds']):
        expected |= {('restricted', experiment, window, group, 'rf') for group in RESTRICTED}
        expected.add(('hr_spo2_exclusion', experiment, window, 'No-HR-SpO2', 'rf'))
    for experiment, group in product(('E1', 'E2'), OMISSIONS + SINGLES):
        expected.add(('focused_modality', experiment, '1min', group, 'rf'))
    actual = [(c['arm'], c['experiment'], c['window'], c['feature_group'], c['model']) for c in configs]
    require(len(configs) == len(expected) == 64 and len(set(actual)) == 64 and set(actual) == expected,
            'Stage 3 inventory is incomplete or contains additional experiments.')
    require(len({c['configuration_id'] for c in configs}) == 64, 'Duplicate Stage 3 configuration IDs.')
    require(sum(c['expected_prediction_rows'] for c in configs) == 4480 and
            sum(c['outer_folds'] for c in configs) == 1280, 'Stage 3 prediction/fold inventory mismatch.')
    return configs


def expected_columns(contract, group):
    """Independent derivation of a feature group from channels/descriptors in source order."""
    require(group in GROUP_CHANNELS, f'Unknown Stage 3 feature group: {group}')
    keep = {name for channel in GROUP_CHANNELS[group] for name in contract['channel_columns'][channel]}
    if group in RESTRICTED_GROUPS:
        descriptors = set(contract['restricted_descriptor_names'])
        keep = {name for name in keep if name.rsplit('_', 1)[0] in descriptors}
    return [name for name in contract['input_ordered_feature_names'] if name in keep]


def check_feature_group(contract, config):
    columns = contract['feature_groups'][config['feature_group']]
    require(columns == expected_columns(contract, config['feature_group']),
            f'Feature group order or membership mismatch: {config["feature_group"]}')
    require(len(columns) == config['candidate_features'], 'Candidate count mismatch.')


def check_native_report(report, run_name):
    """Evidence that the project's own verifier passed on the complete Stage 2 run."""
    require(isinstance(report, dict) and report.get('status') == 'pass' and report.get('run_id') == run_name,
            'Native Stage 2 verification report does not show a pass for this run.')
    require(report.get('configurations') == 168 and report.get('model_outer_folds') == 3360 and
            report.get('prediction_rows') == 11760 and report.get('protected_files_unchanged') is True,
            'Native Stage 2 verification report totals are incomplete.')
    checks = report.get('configuration_checks')
    require(isinstance(checks, list) and len(checks) == 168 and all(x.get('status') == 'pass' for x in checks),
            'Native Stage 2 verification report lacks 168 passing configuration checks.')


def check_stage2_closure(contract, stage2_run, native_report, runtime):
    run = Path(stage2_run).resolve()
    require(run.parent == ROOT / 'results_revision' and run.name.startswith(STAGE2_PREFIX),
            'Stage 2 run must be an identified directory in results_revision.')
    manifest = read_json(run / 'manifest.json')
    require(manifest['status'] == 'complete' and manifest['run_id'] == run.name and
            manifest['contract_digest'] == contract['freeze_sha256'], 'Stage 2 run is not complete for this contract.')
    require(digest(run / 'verification.json') == manifest['verification_sha256'], 'Stage 2 verification record changed.')
    require(manifest['runtime']['sources_sha256'] == runtime['sources_sha256'] and
            manifest['runtime']['packages'] == runtime['packages'],
            'Stage 2 engine sources or dependencies differ from the current ones.')
    report_path = Path(native_report).resolve()
    check_native_report(read_json(report_path), run.name)
    return {'stage2_run_id': run.name, 'stage2_manifest_sha256': digest(run / 'manifest.json'),
            'stage2_verification_sha256': manifest['verification_sha256'],
            'native_verification_report': str(report_path), 'native_verification_sha256': digest(report_path)}


def preflight3(stage2_run=None, native_report=None):
    contract = load_contract()
    configs = stage3_configurations(contract)
    frames = {window: load_input(contract, window) for window in contract['windows_seconds']}
    for config in configs:
        check_feature_group(contract, config)
        require(config['input_sha256'] == contract['inputs'][config['window']]['sha256'] and
                config['input_path'] == contract['inputs'][config['window']]['path'] and
                config['split_reference'] == config['experiment'] and config['model'] == 'rf',
                'Configuration/input identity mismatch.')
        frame, _ = experiment_frame(contract, config, frames[config['window']])
        require(len(frame) == config['expected_prediction_rows'], 'Experiment row count mismatch.')
        require(split_records(frame) == contract['splits'][config['experiment']],
                'Generated splits differ from frozen participant membership.')
    runtime = runtime_snapshot(contract)
    runtime['stage3_sources_sha256'] = {name: digest(ROOT / name) for name in STAGE3_SOURCES}
    protected = protected_hashes(contract)
    closure = check_stage2_closure(contract, stage2_run, native_report, runtime) if stage2_run and native_report else None
    return contract, runtime, protected, {'decision': 'PREFLIGHT_PASS', 'scope': 'Stage 3 launch readiness only',
        'contract_id': contract['contract_id'], 'contract_digest': contract['freeze_sha256'],
        'stage3_configurations': len(configs), 'model_outer_folds': 1280, 'expected_prediction_rows': 4480,
        'classification_executed': False, 'stage2_closure': closure,
        'runtime': runtime, 'protected_file_hashes': protected}


def resolve_run_root(output, stamp):
    folder = (Path(output) if output else ROOT / 'results_revision' / f'{RUN_PREFIX}{stamp}').resolve()
    require(folder.parent == ROOT / 'results_revision' and folder.name.startswith(RUN_PREFIX),
            'Output must be a new stage3_contract_v1_* directory in results_revision.')
    require(not folder.exists(), 'Stage 3 run root already exists; refusing to reuse it.')
    return folder


def archive3(folder, native_report):
    snapshots = folder / 'snapshot'
    snapshots.mkdir()
    for file in (CONTRACT, *(ROOT / 'ReviewerComments' / name for name in
                 ('STAGE1_ANALYSIS_SPECIFICATION.md', 'STAGE1_IMPLEMENTATION_READINESS.md')),
                 *(ROOT / name for name in (*SOURCE_FILES, *STAGE3_SOURCES))):
        shutil.copyfile(file, snapshots / file.name)
    shutil.copyfile(native_report, snapshots / 'stage2_native_verification.json')
    return {str(p.relative_to(folder)): digest(p) for p in sorted(snapshots.iterdir())}


def verify_stage3_run(folder, contract, runtime, require_complete=True):
    from verify_revision_grid import verify_configuration
    folder = Path(folder)
    manifest = read_json(folder / 'manifest.json')
    require(manifest['status'] == ('complete' if require_complete else 'running'), 'Run is not verifiable.')
    require(manifest['contract_digest'] == contract['freeze_sha256'] and manifest['runtime'] == runtime,
            'Run contract/code/environment mismatch.')
    require(manifest['run_id'] == folder.name and folder.name.startswith(RUN_PREFIX), 'Run directory/identifier mismatch.')
    require(manifest['protected_file_hashes'] == protected_hashes(contract), 'Protected historical inventory mismatch.')
    configs = stage3_configurations(contract)
    require(manifest['configuration_ids'] == [c['configuration_id'] for c in configs], 'Run inventory mismatch.')
    expected_names = {'manifest.json', 'snapshot'} | set(manifest['configuration_ids'])
    if require_complete:
        expected_names.add('verification.json')
        require(digest(folder / 'verification.json') == manifest['verification_sha256'],
                'Run verification checksum mismatch.')
    require({p.name for p in folder.iterdir()} == expected_names, 'Missing/extra run entries.')
    for path, expected in manifest['snapshot_sha256'].items():
        require(digest(folder / path) == expected, 'Archived contract/source snapshot changed.')
    for name in (*SOURCE_FILES, *STAGE3_SOURCES):
        require(manifest['snapshot_sha256'][f'snapshot/{name}'] == digest(ROOT / name), f'Source changed since run: {name}')
    for relative, expected in manifest['protected_file_hashes'].items():
        require(digest(ROOT / relative) == expected, f'Protected historical file changed: {relative}')
    checks = [verify_configuration(folder / c['configuration_id'], contract, c, runtime, manifest['run_id'])
              for c in configs]
    require(sum(x['prediction_rows'] for x in checks) == 4480 and sum(x['outer_folds'] for x in checks) == 1280,
            'Run prediction/fold total mismatch.')
    return {'status': 'pass', 'run_id': manifest['run_id'], 'stage': 3, 'configurations': len(checks),
            'model_outer_folds': sum(x['outer_folds'] for x in checks),
            'prediction_rows': sum(x['prediction_rows'] for x in checks), 'configuration_checks': checks,
            'stage2_closure': manifest['preflight']['stage2_closure'], 'protected_files_unchanged': True,
            'statistical_inference': 'not generated; frozen statistical implementation is a later gate'}


def run_stage3(output, stage2_run, native_report):
    from run_revision_grid import execute_configuration
    folder = resolve_run_root(output, datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    contract, runtime, protected, report = preflight3(stage2_run, native_report)
    require(report['stage2_closure'] is not None, 'Execution requires Stage 2 closure evidence.')
    configs = stage3_configurations(contract)
    folder.mkdir(exist_ok=False)
    record = {'status': 'running', 'run_id': folder.name, 'stage': 3, 'contract_digest': contract['freeze_sha256'],
        'runtime': runtime, 'protected_file_hashes': protected, 'preflight': report,
        'configuration_ids': [c['configuration_id'] for c in configs],
        'snapshot_sha256': archive3(folder, native_report)}
    write_json(folder / 'manifest.json', record)
    try:
        for config in configs:
            execute_configuration(folder / config['configuration_id'], contract, config, runtime, record['run_id'])
        result = verify_stage3_run(folder, contract, runtime, require_complete=False)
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
    mode.add_argument('--execute', action='store_true', help='Explicitly launch all 64 Stage 3 configurations.')
    mode.add_argument('--verify', type=Path, help='Read-only verification of a completed Stage 3 run.')
    mode.add_argument('--preflight', action='store_true', help='Validate contract only (the default).')
    parser.add_argument('--output', type=Path, help='New Stage 3 run directory; requires --execute.')
    parser.add_argument('--stage2-run', type=Path, help='Completed Stage 2 run directory.')
    parser.add_argument('--stage2-native-report', type=Path,
                        help='Saved JSON output of the native Stage 2 verifier (status pass, 168 configurations).')
    parser.add_argument('--report', type=Path, help='Write a new preflight report; never overwrite.')
    args = parser.parse_args()
    if args.output and not args.execute:
        parser.error('--output requires --execute')
    if args.execute and not (args.stage2_run and args.stage2_native_report):
        parser.error('--execute requires --stage2-run and --stage2-native-report')
    if args.report and (args.execute or args.verify):
        parser.error('--report applies only to preflight')
    if args.verify:
        contract = load_contract()
        runtime = runtime_snapshot(contract)
        runtime['stage3_sources_sha256'] = {name: digest(ROOT / name) for name in STAGE3_SOURCES}
        result = verify_stage3_run(args.verify.resolve(), contract, runtime)
    elif args.execute:
        result = run_stage3(args.output, args.stage2_run, args.stage2_native_report)
    else:
        result = preflight3(args.stage2_run, args.stage2_native_report)[3]
        if args.report:
            require(not args.report.exists(), 'Preflight report exists; refusing overwrite.')
            require(args.report.resolve().is_relative_to(ROOT / 'results_revision'),
                    'Preflight evidence belongs in results_revision.')
            write_json(args.report, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
