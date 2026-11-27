"""Independent advanced benchmark, preserving the original frozen results."""
import argparse,csv,json
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import lru_cache
import joblib
from robustnav.advanced import advanced_scenario,complexity,geometry_id,tasks
from robustnav.experiment import episode,CONTROLLERS
from robustnav.noise import STRESS_CONDITIONS
OUT=Path('reports/advanced')
SEEDS=(31,32,33)
@lru_cache(maxsize=12)
def model(c,s,version):
    return joblib.load(f'models/{c}_{s}.joblib' if version=='v1' else f'models/advanced/{c}_{s}.joblib') if c.endswith('mlp') else None

def run_map(task):
    k,s,split,version=task; sc=advanced_scenario(k,s)
    manifest={'split':split,'map_id':sc.map_id,'geometry_id':geometry_id(sc),'scenario':asdict(sc),'complexity':complexity(sc)}
    rows=[]; traces=[]
    seeds=(31,) if split=='development' else SEEDS
    conditions=('clean','strong') if split=='development' else tuple(STRESS_CONDITIONS)
    for seed in seeds:
        for c in CONTROLLERS:
            for cond in conditions:
                trace=split in ('test','fresh_test') and s%1000==0 and seed==31 and cond=='strong'
                row,_,_,tr=episode(sc,c,cond,s*1000+seed,model(c,seed,version),trace=trace)
                row.update(seed=seed,noise_seed=s*1000+seed,version=version)
                rows.append(row)
                if trace: traces.append({'outcome':row,'trace':tr})
    return manifest,rows,traces

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--split',choices=('development','test'),required=True); p.add_argument('--version',choices=('v1',),default='v1'); p.add_argument('--workers',type=int,default=4); a=p.parse_args()
    if a.split=='test' and a.version!='v1': p.error('Original advanced test is reserved for frozen V1')
    if a.split=='fresh_test' and a.version!='v2': p.error('Fresh test reserved for V2')
    OUT.mkdir(parents=True,exist_ok=True); prefix=f'{a.split}_{a.version}'
    manifest=[]; rows=[]; traces=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for entry,r,tr in pool.map(run_map,[(k,s,a.split,a.version) for k,s in tasks(a.split)]):
            manifest.append(entry); rows.extend(r); traces.extend(tr)
            print(prefix,len(manifest),'maps',len(rows),'episodes',flush=True)
    assert len({m['geometry_id'] for m in manifest})==len(manifest)
    assert len({(r['map_id'],r['controller'],r['condition'],r['seed']) for r in rows})==len(rows)
    (OUT/f'{prefix}_manifest.json').write_text(json.dumps(manifest,indent=2)); write_csv(OUT/f'{prefix}.csv',rows)
    if traces: (OUT/f'{prefix}_traces.json').write_text(json.dumps(traces))
    import pandas as pd
    d=pd.DataFrame(rows); print(d.groupby(['controller','condition']).status.value_counts().unstack(fill_value=0),flush=True)
if __name__=='__main__': main()
