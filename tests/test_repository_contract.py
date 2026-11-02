"""Input inventory and negative-control verification of the public command."""
from pathlib import Path
import json,shutil,subprocess,sys,tempfile
from collections import Counter
import pandas as pd
from experiments import load_config,load_frame
ROOT=Path(__file__).resolve().parents[1]

def test_exact_inventory_and_prespecified_sensor_columns():
    c=load_config();configs=c['configurations']
    assert len(configs)==len({r['configuration_id'] for r in configs})==232
    assert Counter(r['arm'] for r in configs)==dict(main=144,acc_simple=12,reference=12,restricted=36,hr_spo2_exclusion=12,focused_modality=16)
    widths={'Full':245,'No-ACC':140,'ACC-only':105,'ACC-simple':6,'restricted_Full':28,'restricted_No-ACC':16,'restricted_ACC-only':12,'No-HR-SpO2':175}
    for name,n in widths.items():assert len(c['feature_groups'][name])==n
    for name,columns in c['feature_groups'].items():
        assert columns==[x for x in c['input_ordered_feature_names'] if x in set(columns)]
        if name.startswith('restricted_'):
            assert {x.rsplit('_',1)[0] for x in columns}=={'mean','median','standardDeviation','meanAbsoluteValue'}
    assert {x.rsplit('_',1)[0] for x in c['feature_groups']['ACC-simple']}=={'standardDeviation','meanAbsoluteValue'}
    assert {x.rsplit('_',1)[1] for x in c['feature_groups']['ACC-simple']}=={'Acc-1','Acc-2','Acc-3'}
    assert {x.rsplit('_',1)[1] for x in c['feature_groups']['No-ACC']}=={'HR','SpO2','EDA','Temp'}
    assert all(r['window']=='1min' for r in configs if r['arm']=='focused_modality')
    for r in configs:
        frame,rows=load_frame(c,r)
        assert len(frame)==r['expected_prediction_rows']
        assert frame.shape[1]-2==r['candidate_features']
        assert len(rows)==len(frame)
    assert Counter(r['family'] for r in c['statistics']['contrasts'])==dict(P1=4,S1=92,D1=10,D2=110,C1=36,R1=12,R2=36,R3=28)

def test_verifier_detects_a_changed_prediction():
    cid='main__E1__1min__Full__rf'
    with tempfile.TemporaryDirectory(prefix='verifier-test-',dir=ROOT/'results') as tmp:
        root=Path(tmp);d=root/'evaluations'/cid
        shutil.copytree(ROOT/'results/reference/evaluations'/cid,d)
        cmd=[sys.executable,str(ROOT/'scripts/verify_results.py'),'--input',str(root),'--allow-partial','--report',str(root/'validation.json')]
        passed=subprocess.run(cmd,capture_output=True,text=True)
        assert passed.returncode==0,passed.stdout+passed.stderr
        p=pd.read_csv(d/'predictions.csv');p.loc[0,'predicted_code']=2 if p.loc[0,'predicted_code']!=2 else 4
        p.to_csv(d/'predictions.csv',index=False)
        failed=subprocess.run(cmd,capture_output=True,text=True)
        assert failed.returncode!=0
        report=json.loads((root/'validation.json').read_text())
        assert report['status']=='FAIL'
        assert any(x['metric']=='prediction mismatches' and x['status']=='FAIL' for x in report['checks'])
