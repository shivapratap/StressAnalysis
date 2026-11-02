#!/usr/bin/env python3
"""Independent prediction-to-score verification; never trains or substitutes references."""
from pathlib import Path
import argparse,json,hashlib,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
CLASSES={'E1':[1,2,4,6],'E2':[2,4,6]}
KEYS=['subject','original_row','true_code']

def subject_metrics(p,experiment):
    labels=CLASSES[experiment];rows=[]
    if sorted(p.subject.unique())!=list(range(1,21)):raise ValueError('Expected participants 1–20')
    if len(p)!=20*len(labels) or p.duplicated(['subject','true_code']).any():raise ValueError('Incomplete/duplicate participant-condition keys')
    if set(p.true_code)!=set(labels) or not set(p.predicted_code).issubset(labels):raise ValueError('Unexpected class code')
    for subject,g in p.groupby('subject',sort=True):
        if sorted(g.true_code)!=labels:raise ValueError('Missing fixed class')
        scores=[]
        for c in labels:
            tp=((g.true_code==c)&(g.predicted_code==c)).sum()
            fp=((g.true_code!=c)&(g.predicted_code==c)).sum()
            fn=((g.true_code==c)&(g.predicted_code!=c)).sum()
            denom=2*tp+fp+fn;scores.append(2*tp/denom if denom else 0.)
        rows.append((subject,np.mean(scores),int((g.true_code!=g.predicted_code).sum())))
    return pd.DataFrame(rows,columns=['subject','f1','errors'])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'results/generated')
    parser.add_argument('--report',type=Path,default=ROOT/'results/validation.json')
    parser.add_argument('--audit-reference',action='store_true',help='Explicitly audit supplied ledgers; this is not a fresh model rerun')
    parser.add_argument('--statistics-dir',type=Path,help='Optional separately recomputed statistics directory')
    parser.add_argument('--allow-partial',action='store_true',help='Permit missing configurations, reported as incomplete coverage')
    a=parser.parse_args();a.input=a.input.resolve();ref=ROOT/'results/reference'
    if a.input==ref and not a.audit_reference:parser.error('Reference input requires --audit-reference')
    if a.audit_reference and a.input!=ref:parser.error('--audit-reference requires --input results/reference')
    if not a.report.resolve().is_relative_to(ROOT/'results') or a.report.resolve().is_relative_to(ref):parser.error('Report must be written under results/, outside reference/')
    checks=[];computed={};preds={}
    def check(config,metric,expected,observed,tol=1e-12,source='reference ledger'):
        try:
            ok=bool(np.isfinite(float(observed)) and abs(float(expected)-float(observed))<=tol)
        except (ValueError,TypeError):ok=bool(expected==observed)
        checks.append(dict(configuration=config,metric=metric,expected=expected,observed=observed,tolerance=tol,status='PASS' if ok else 'FAIL',likely_source='' if ok else source))
    source_manifest=json.loads((ROOT/'docs/SOURCE_MANIFEST.json').read_text())
    for item in source_manifest:
        dest=item['destination']
        if dest.startswith(('results/reference/','data/features/')):
            path=ROOT/dest
            observed=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else 'MISSING'
            check(dest,'supplied source SHA-256',item['sha256'],observed,0,'reference/input integrity')
    cfg=json.loads((ROOT/'configs/revised_analysis.yaml').read_text());ids={c['configuration_id'] for c in cfg['configurations']}
    present={p.name for p in (a.input/'evaluations').glob('*') if (p/'predictions.csv').exists() and (not (p/'run.json').exists() or json.loads((p/'run.json').read_text()).get('status')=='complete')}
    missing=sorted(ids-present);unexpected=sorted(present-ids)
    check('inventory','unexpected configurations',0,len(unexpected),0)
    if not a.allow_partial:check('inventory','evaluations',232,len(present&ids),0)
    for c in cfg['configurations']:
        cid=c['configuration_id'];folder=a.input/'evaluations'/cid
        if cid not in present:continue
        try:
            p=pd.read_csv(folder/'predictions.csv');p=p.sort_values(KEYS).reset_index(drop=True)
            rp=pd.read_csv(ref/'evaluations'/cid/'predictions.csv').sort_values(KEYS).reset_index(drop=True)
            expected_keys=pd.DataFrame(cfg['inputs'][c['window']]['keys'],columns=['subject','true_code'])
            expected_keys['original_row']=expected_keys.index
            expected_keys=expected_keys[expected_keys.true_code.isin(CLASSES[c['experiment']])].sort_values(KEYS).reset_index(drop=True)
            check(cid,'input observation keys',True,p[KEYS].equals(expected_keys[KEYS]),0,'input row identity or stage mapping')
            check(cid,'reference observation keys',True,p[KEYS].equals(rp[KEYS]),0,'participant alignment')
            check(cid,'prediction mismatches',0,int((p.predicted_code.to_numpy()!=rp.predicted_code.to_numpy()).sum()),0,'software defaults, feature order, nested model selection or seeds')
            s=subject_metrics(p,c['experiment']);computed[cid]=s;preds[cid]=p
            saved=pd.read_csv(folder/'subject_scores.csv').sort_values('subject');rs=pd.read_csv(ref/'evaluations'/cid/'subject_scores.csv').sort_values('subject')
            check(cid,'participant keys',True,s.subject.tolist()==saved.subject.tolist()==rs.subject.tolist(),0)
            for col in ['f1','errors']:
                check(cid,f'computed vs saved participant {col} max deviation',0,float(np.max(np.abs(s[col].values-saved[col].values))))
                check(cid,f'computed vs reference participant {col} max deviation',0,float(np.max(np.abs(s[col].values-rs[col].values))))
            vals=s.f1.values
            lo,hi=np.percentile(np.random.default_rng(0).choice(vals,(1000,20)).mean(1),[2.5,97.5],method='linear')
            metrics={'f1_mean':vals.mean(),'f1_sd':vals.std(ddof=1),'f1_min':vals.min(),'f1_max':vals.max(),'f1_ci_low':lo,'f1_ci_high':hi,'total_errors':s.errors.sum(),'participants_with_errors':(s.errors>0).sum()}
            sm=pd.read_csv(folder/'summary.csv').iloc[0];rm=pd.read_csv(ref/'evaluations'/cid/'summary.csv').iloc[0]
            pooled=[]
            for code in CLASSES[c['experiment']]:
                tp=int(((p.true_code==code)&(p.predicted_code==code)).sum())
                fp=int(((p.true_code!=code)&(p.predicted_code==code)).sum())
                fn=int(((p.true_code==code)&(p.predicted_code!=code)).sum())
                pooled.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
            metrics.update(nonperfect_participants=int((vals<1).sum()),errors_mean=s.errors.mean(),
                           errors_sd=s.errors.std(ddof=1),errors_min=s.errors.min(),errors_max=s.errors.max(),pooled_macro_f1=float(np.mean(pooled)))
            for name,value in metrics.items():
                check(cid,'recomputed vs saved '+name,float(sm[name]),float(value))
                check(cid,'recomputed vs reference '+name,float(rm[name]),float(value))
            for file,cols in [('selected_features.csv',['fold','feature']),('best_parameters.csv',['fold','best_params'])]:
                f=folder/file;r=ref/'evaluations'/cid/file
                if f.exists():
                    x=pd.read_csv(f)[cols].sort_values(cols).reset_index(drop=True);y=pd.read_csv(r)[cols].sort_values(cols).reset_index(drop=True)
                    check(cid,file,True,x.equals(y),0,'feature ordering, library settings or tuning ties')
        except Exception as exc:check(cid,'read/validation', 'valid evaluation',f'{type(exc).__name__}: {exc}',0)
    # Printed values are assertions only; generated metrics come solely from predictions.
    headline={'Full':(.983,.956),'ACC-only':(.917,.956),'No-ACC':(.752,.628),'restricted_Full':(.983,.978),'ACC-simple':(.850,.978)}
    for group,values in headline.items():
        arm='restricted' if group.startswith('restricted_') else 'acc_simple' if group=='ACC-simple' else 'main'
        for e,v in zip(['E1','E2'],values):
            cid=f'{arm}__{e}__1min__{group}__rf'
            if cid in computed:check(cid,'manuscript rounded mean F1',v,float(computed[cid].f1.mean()),.000500000001,'manuscript rounding or scientific discrepancy')
    for e,v in [('E1',.231),('E2',.328)]:
        aa=f'main__{e}__1min__Full__rf';bb=f'main__{e}__1min__No-ACC__rf'
        if aa in computed and bb in computed:check(e,'one-minute Full minus No-ACC',v,float((computed[aa].f1-computed[bb].f1).mean()),.000500000001)
    for m in ['logreg','rf','svm','xgb']:
        aa=f'main__E2__1min__Full__{m}';bb=f'main__E2__1min__ACC-only__{m}'
        if aa in preds and bb in preds:check(m,'E2 Full/ACC-only agreements',60,int((preds[aa].predicted_code==preds[bb].predicted_code).sum()),0)
    for e,n in [('E1',1),('E2',2)]:
        cid=f'main__{e}__1min__Full__rf'
        if cid in computed:check(cid,'one-minute RF errors',n,int(computed[cid].errors.sum()),0)
    cid='main__E2__3min__Full__rf'
    if cid in preds:
        p=preds[cid]
        for t,q,n in [(4,6,11),(6,4,5)]:check(cid,f'class {t} -> {q}',n,int(((p.true_code==t)&(p.predicted_code==q)).sum()),0)
    # Independently transcribed/extracted compact-supplement Table S1 values.
    fixture=ROOT/'docs/manuscript_values.json'
    if fixture.exists():
        for cid,v in json.loads(fixture.read_text()).items():
            if cid in computed:check(cid,'Sup.pdf Table S1 rounded mean',v,float(computed[cid].f1.mean()),.000500000001,'supplement table discrepancy')
    supp=ROOT/'docs/supplement_values.json'
    if supp.exists():
        fixture=json.loads(supp.read_text())
        for item in fixture['models']:
            cid=item['configuration_id']
            if cid in computed:
                check(cid,'Sup.pdf S2/S3 rounded F1',item['mean'],float(computed[cid].f1.mean()),.000500000001)
                if 'errors' in item:check(cid,'Sup.pdf S2 errors',item['errors'],int(computed[cid].errors.sum()),0)
        for item in fixture['emotional']:
            cid=item['configuration_id']
            if cid in preds:
                p=preds[cid];tp=int(((p.true_code==6)&(p.predicted_code==6)).sum());n=int((p.predicted_code==6).sum())
                check(cid,'Sup.pdf S4 Emotional correct',item['correct'],tp,0)
                check(cid,'Sup.pdf S4 Emotional precision',item['precision'],tp/n if n else 0.,.000500000001)
    # Compare regenerated statistics in all numeric columns and all durable keys.
    stats_coverage={}
    for file,keys in [('contrast_results.csv',['contrast_id','family','A','B']),('omnibus_O1_results.csv',['experiment','feature_group','model'])]:
        path=(a.statistics_dir or (a.input/'statistics'))/file;expected=ref/'statistics'/file
        stats_coverage[file]=path.exists()
        if path.exists():
            x=pd.read_csv(path).sort_values(keys).reset_index(drop=True);y=pd.read_csv(expected).sort_values(keys).reset_index(drop=True)
            check(file,'keys',True,x[keys].equals(y[keys]),0)
            check(file,'row count',len(y),len(x),0)
            check(file,'expected columns present',True,set(y.columns).issubset(x.columns),0)
            for col in y.select_dtypes(include=['bool','object']).columns:
                if col in x:check(file,col+' values',True,x[col].fillna('').equals(y[col].fillna('')),0)
            if file=='contrast_results.csv' and supp.exists():
                for item in fixture['families']:
                    rows=x[x.family==item['family']]
                    for name,value in [('m',len(rows)),('sign',int(rows['sign_holm_le_0.05'].sum())),('flip',int(rows['signflip_holm_le_0.05'].sum()))]:
                        check(item['family'],'Sup.pdf S5 '+name,item[name],value,0)
            for col in y.select_dtypes(include='number').columns:
                if col not in x:check(file,col,'present','missing',0);continue
                same_null=x[col].isna().equals(y[col].isna());check(file,col+' missing pattern',True,same_null,0)
                if same_null:
                    diff=np.abs(x[col]-y[col]).dropna();check(file,col+' max deviation',0,float(diff.max()) if len(diff) else 0,1e-9 if col=='statistic' else 1e-12,'statistics implementation, participant pairing or RNG/software differences')
        elif not a.allow_partial:check(file,'statistics present',True,False,0)
    failures=[c for c in checks if c['status']=='FAIL']
    report={'mode':'supplied_reference_audit' if a.audit_reference else 'fresh_output_comparison','input':str(a.input),'evaluations_checked':len(computed),
            'main_evaluations_checked':sum(cid.startswith('main__') for cid in computed),'complete_model_coverage':not missing and not unexpected,
            'missing_configurations':missing,'unexpected_configurations':unexpected,'statistics_coverage':stats_coverage,
            'checks':checks,'failed_checks':len(failures),'status':'PASS' if not failures else 'FAIL',
            'limitations':['A reference audit does not validate a fresh training rerun.','See docs/DISCREPANCIES.md for manuscript wording and runtime inconsistencies.']}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f"{report['status']}: {len(computed)}/232 evaluations; {len(checks)} checks; {len(failures)} failures. Report: {a.report}")
    return bool(failures)
if __name__=='__main__':sys.exit(main())
