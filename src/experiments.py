"""Portable runner adapted from the corrected run_revision_grid.py exporter."""
from pathlib import Path
import hashlib, json, platform, importlib.metadata, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from core_pipeline import run_loso_experiment, PARAM_GRIDS, BASE_MODELS
ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_config():
    # JSON is a YAML 1.2 subset; no YAML-specific parser or tags are required.
    c = json.loads((ROOT / 'configs/revised_analysis.yaml').read_text())
    if PARAM_GRIDS != c['hyperparameter_grids']:
        raise ValueError('Engine hyperparameter grids differ from configuration')
    return c

def load_frame(c, config):
    item = c['inputs'][config['window']]
    path = ROOT / item['path']
    if digest(path) != item['sha256']:
        raise ValueError(f'Input checksum mismatch: {path}')
    full = pd.read_csv(path)
    assert full.columns.tolist() == ['Subject', 'Stress Stage'] + c['input_ordered_feature_names']
    assert full[['Subject', 'Stress Stage']].values.tolist() == item['keys']
    assert full.shape == (80, 247) and np.isfinite(full.iloc[:, 2:].values).all()
    mapping = c['class_mapping'][config['experiment']]
    mask = full['Stress Stage'].isin(mapping['source_codes'])
    frame = full.loc[mask, ['Subject', 'Stress Stage'] + c['feature_groups'][config['feature_group']]].reset_index(drop=True)
    assert frame.Subject.nunique() == 20 and not frame.duplicated(['Subject', 'Stress Stage']).any()
    return frame, full.index[mask].to_numpy()

def runtime():
    packages = {p: importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','joblib','xgboost']}
    return {'python': platform.python_version(), 'packages': packages,
            'sources': {p.name:digest(p) for p in (ROOT/'src').glob('*.py')},
            'configuration_sha256':digest(ROOT/'configs/revised_analysis.yaml')}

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
    # Portable CSV ledgers suffice; no pickled estimators are distributed.

def execute(config, output, jobs=2):
    c = load_config()
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT/'results') or output.is_relative_to(ROOT/'results/reference'):
        raise ValueError('Write training outputs below results/, outside results/reference/')
    output.mkdir(parents=True, exist_ok=True)
    folder = output/'evaluations'/config['configuration_id']
    identity = {'config':config, 'runtime':runtime(), 'jobs':jobs}
    identity_path = folder/'run.json'
    if identity_path.exists():
        prior = json.loads(identity_path.read_text())
        if prior['status'] == 'complete' and prior['identity'] == identity and all(digest(folder/f)==h for f,h in prior['sha256'].items()):
            print('Verified resume:', config['configuration_id'], flush=True)
            return
        raise ValueError(f'Incomplete, changed, or incompatible result at {folder}; use a new output directory')
    folder.mkdir(parents=True, exist_ok=False)
    record = {'status':'running','identity':identity}
    identity_path.write_text(json.dumps(record,indent=2))
    try:
        frame, original_rows = load_frame(c,config)
        with warnings.catch_warnings(record=True) as seen, joblib.parallel_config(backend='threading'):
            warnings.simplefilter('always')
            result = run_loso_experiment(frame,k=10,corr_threshold=.95,tune=True,
                models=[config['model']],n_inner_splits=5,n_jobs=jobs,
                class_labels=c['class_mapping'][config['experiment']]['labels'],
                label=config['configuration_id'],capture_inner_features=True)
        c['contract_id']='standalone_revised_v1'
        export_result(result,folder,c,config,'fresh',frame,original_rows)
        (folder/'warnings.json').write_text(json.dumps([{'category':w.category.__name__,'message':str(w.message)} for w in seen],indent=2))
        record.update(status='complete',sha256={p.name:digest(p) for p in folder.iterdir() if p.name!='run.json'})
    except Exception as exc:
        record.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        identity_path.write_text(json.dumps(record,indent=2))
