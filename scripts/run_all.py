#!/usr/bin/env python3
"""Run precisely the corrected model inventory; filter for a smaller real-data run."""
from pathlib import Path
import os,sys,argparse
ROOT=Path(__file__).resolve().parents[1]
# Set before importing NumPy/sklearn. For macOS XGBoost, use sklearn's bundled OpenMP.
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'
for path in (ROOT/'.venv/lib').glob('python*/site-packages/sklearn/.dylibs'):
    if (path/'libomp.dylib').exists() and sys.platform=='darwin' and not os.environ.get('REVISED_OMP_READY'):
        os.environ['DYLD_LIBRARY_PATH']=str(path)+(':'+os.environ['DYLD_LIBRARY_PATH'] if os.environ.get('DYLD_LIBRARY_PATH') else '')
        os.environ['REVISED_OMP_READY']='1'; os.execv(sys.executable,[sys.executable,*sys.argv])
sys.path.insert(0,str(ROOT/'src'))
from experiments import load_config,execute

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/generated')
    p.add_argument('--experiment',choices=['E1','E2'])
    p.add_argument('--window',choices=['30s','1min','2min','3min','4min','5min'])
    p.add_argument('--model',choices=['logreg','rf','svm','xgb','dummy'])
    p.add_argument('--feature-group')
    p.add_argument('--arm',choices=['main','acc_simple','reference','restricted','hr_spo2_exclusion','focused_modality'])
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--workers',type=int,default=1,help='Independent configurations in parallel; each retains the identical two-job inner search')
    p.add_argument('--list',action='store_true',help='List selected configurations without training')
    p.add_argument('--smoke',action='store_true',help='One complete 20-fold E2 one-minute ACC-simple LR run; outside paper inventory')
    args=p.parse_args()
    if args.jobs<1 or args.workers<1:p.error('--jobs and --workers must be positive')
    configs=load_config()['configurations']
    if args.smoke:
        configs=[dict(next(c for c in configs if c['configuration_id']=='acc_simple__E2__1min__ACC-simple__rf'))]
        configs[0].update(model='logreg',configuration_id='smoke__E2__1min__ACC-simple__logreg',arm='smoke')
    else:
        configs=[c for c in configs if all(getattr(args,key) is None or c[key]==getattr(args,key) for key in ['experiment','window','model','feature_group','arm'])]
    if not configs:p.error('No manuscript configurations match these filters')
    print(f'{len(configs)} configurations selected',flush=True)
    if args.list:
        for c in configs:print(c['configuration_id'])
    elif args.workers==1:
        for c in configs:execute(c,args.output,args.jobs)
    else:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(execute,c,args.output,args.jobs):c['configuration_id'] for c in configs}
            for f in as_completed(futures):
                f.result();print('Completed:',futures[f],flush=True)
if __name__=='__main__':main()
