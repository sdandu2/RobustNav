"""Paired evaluation, with frozen map IDs and model seeds."""
import argparse, csv, json, math
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import joblib
from robustnav.scenarios import scenario, SPLITS, KINDS
from robustnav.experiment import episode,CONTROLLERS
from robustnav.noise import CONDITIONS

@lru_cache(maxsize=100)
def get_scenario(k,s): return scenario(k,s)
@lru_cache(maxsize=6)
def get_model(c,seed): return joblib.load(f'models/{c}_{seed}.joblib') if c.endswith('mlp') else None

def run(task):
    k,s,c,n,seed,ablate=task
    sc=get_scenario(k,s)
    # Paired random streams, unique across maps and repetitions, shared across controllers.
    noise_seed=int(s)*1000+int(seed)
    row,_,_,_=episode(sc,c,n,noise_seed,get_model(c,seed),ablate=ablate)
    row['seed']=seed; row['noise_seed']=noise_seed; row['ablate']=ablate
    return row

def main():
    p=argparse.ArgumentParser(); p.add_argument('--split',choices=['validation','test'],default='validation'); p.add_argument('--all-seeds',action='store_true'); p.add_argument('--ablate',action='store_true'); a=p.parse_args()
    base,n=SPLITS[a.split]; seeds=(31,32,33) if a.all_seeds else (31,)
    cs=('clean_mlp','robust_mlp') if a.ablate else CONTROLLERS
    conditions=('clean',) if a.ablate else tuple(CONDITIONS)
    tasks=[(k,base+i*1000+j,c,cond,seed,a.ablate) for i,k in enumerate(KINDS) for j in range(n) for seed in seeds for c in cs for cond in conditions]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[]
        for row in pool.map(run,tasks,chunksize=6):
            rows.append(row)
            if len(rows)%120==0: print('completed',len(rows),'/',len(tasks),flush=True)
    assert len(rows)==len(tasks) and len({(r['map_id'],r['controller'],r['condition'],r['seed']) for r in rows})==len(rows)
    path=Path(f'reports/{a.split}{"_ablation" if a.ablate else ""}.csv')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for c in cs:
        for cond in conditions:
            sub=[r for r in rows if r['controller']==c and r['condition']==cond]
            print(c,cond,len(sub),sum(r['status']=='success' for r in sub),sum(r['status']=='collision' for r in sub),flush=True)
if __name__=='__main__': main()
