"""Run the corrected manuscript display scripts against selected saved outputs."""
from pathlib import Path
import os,sys,runpy
from tables import collect

def generate(input_dir,output):
    input_dir=Path(input_dir).resolve();output=Path(output).resolve()
    os.environ['REVISED_INPUT']=str(input_dir);os.environ['REVISED_OUTPUT']=str(output)
    scripts=Path(__file__).resolve().parent/'display'
    sys.path.insert(0,str(scripts));sys.modules.pop('common',None)
    (output/'data').mkdir(parents=True,exist_ok=True)
    r,s,_=collect(input_dir)
    if len(r)!=232:raise ValueError('All 232 evaluations are required for the complete manuscript figure set')
    r.to_csv(output/'data/all_configs_recomputed_from_ledgers.csv',index=False)
    s.to_csv(output/'data/participant_scores_recomputed.csv',index=False)
    for name in ['03_fig2_and_S1.py','04_fig3_and_S2.py','05_fig4.py','06_table1.py']:
        runpy.run_path(str(scripts/name),run_name='__main__')
    print(f'Figures generated in {output}')
