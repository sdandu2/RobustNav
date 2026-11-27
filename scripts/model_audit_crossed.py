"""Cross model initialization and fresh corruption streams on frozen advanced maps."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import argparse, joblib, pandas as pd
from robustnav.advanced import tasks, advanced_scenario
from robustnav.experiment import episode
OUT=Path('reports/model_audit')
MODELS=('clean_mlp','robust_mlp'); SEEDS=(31,32,33); STREAMS=(101,202,303); CONDITIONS=('severe','extreme')
@lru_cache(maxsize=6)
def load(c,s): return joblib.load(f'models/{c}_{s}.joblib')
def run(task):
    k,s=task; sc=advanced_scenario(k,s); rows=[]
    for model_seed in SEEDS:
        for stream in STREAMS:
            for cond in CONDITIONS:
                for c in MODELS:
                    row,*_=episode(sc,c,cond,s*1000+stream,load(c,model_seed))
                    row.update(model_seed=model_seed,stream=stream,noise_seed=s*1000+stream)
                    rows.append(row)
    return rows
def main():
    p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=4); a=p.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,rs in enumerate(pool.map(run,tasks('test')),1):
            rows.extend(rs)
            if i%10==0: print(f'{i}/60 maps, {len(rows)} episodes',flush=True)
    df=pd.DataFrame(rows); assert len(df)==2160 and not df.duplicated(['map_id','controller','condition','model_seed','stream']).any()
    df.to_csv(OUT/'crossed_episodes.csv',index=False)
    print(df.groupby(['controller','condition','model_seed']).status.value_counts().unstack(fill_value=0).to_string(),flush=True)
if __name__=='__main__': main()
