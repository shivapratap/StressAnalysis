#!/usr/bin/env python3
"""Generate statistics, tables or manuscript plots from saved ledgers."""
from pathlib import Path
import sys,argparse,importlib.util
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('action',choices=['statistics','tables','figures'])
p.add_argument('--input',type=Path,default=ROOT/'results/generated')
p.add_argument('--output',type=Path)
a=p.parse_args()
a.input=a.input.resolve()
output=(a.output or (a.input/'statistics' if a.action=='statistics' else ROOT/'results/reports'/a.input.name/a.action)).resolve()
if not output.is_relative_to(ROOT/'results') or output.is_relative_to(ROOT/'results/reference'):
    p.error('Outputs must stay under results/, outside reference/')
if a.action=='statistics':
    spec=importlib.util.spec_from_file_location('revised_statistics',ROOT/'src/statistics.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.run(a.input,output)
elif a.action=='tables':
    from tables import generate
    generate(a.input,output)
    # Source-annotation/settings tables are not model estimates. Keep provenance explicit.
    import json,shutil,pandas as pd
    c=json.loads((ROOT/'configs/revised_analysis.yaml').read_text())
    settings=[{'component':k,'specification':json.dumps(v,sort_keys=True)} for k,v in c['hyperparameter_grids'].items()]
    settings += [{'component':k+' fixed/default settings','specification':json.dumps(v,sort_keys=True)} for k,v in c['estimator_parameter_snapshot'].items()]
    settings += [{'component':'preprocessing','specification':'StandardScaler; zero variance; absolute Pearson >0.95 with any earlier column; ANOVA cap10'},
                 {'component':'outer/inner','specification':'20 LOSO folds; five-fold GroupKFold, no shuffle'},
                 {'component':'software','specification':'Tested Python 3.12.5; exact packages in requirements.lock.txt; supplied S7 says Python3.10 (see discrepancy report)'}]
    pd.DataFrame(settings).to_csv(output/'Table_S7_settings.csv',index=False)
    pd.DataFrame({'exported_descriptor':list(dict.fromkeys(name.rsplit('_',1)[0] for name in c['input_ordered_feature_names']))}).to_csv(output/'descriptor_inventory.csv',index=False)
    annotation=ROOT/'results/reference/annotations/raw_stage_segments.csv'
    if annotation.exists():
        shutil.copyfile(annotation,output/'Table_S6_annotation_source.csv')
        (output/'Table_S6_PROVENANCE.md').write_text('Copied verified official-WFDB annotation source; independent of model predictions. Stage boundaries, not physiological response onset. See docs/artwork/FIGURE1_ANNOTATION_DISCREPANCY_REPORT.md.\n')
else:
    from figures import generate
    generate(a.input,output)
