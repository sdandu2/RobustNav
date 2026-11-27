"""Map-stratified paired bootstrap, conditional on fixed model seeds and noise streams."""
from pathlib import Path
import pandas as pd,numpy as np
OUT=Path('reports/model_audit')
def main():
    d=pd.read_csv(OUT/'crossed_episodes.csv'); d['success']=d.status.eq('success'); rng=np.random.default_rng(31); rows=[]
    for cond in ['severe','extreme']:
        a=d[d.condition==cond].pivot(index=['map_id','kind','model_seed','stream'],columns='controller',values=['success','elapsed_seconds'])
        diff=pd.DataFrame({'success':a['success']['robust_mlp'].astype(float)-a['success']['clean_mlp'].astype(float),'time':a['elapsed_seconds']['clean_mlp'].astype(float)-a['elapsed_seconds']['robust_mlp'].astype(float)}).groupby(['map_id','kind']).mean().reset_index()
        groups=[g[['success','time']].to_numpy() for _,g in diff.groupby('kind')]; bs=np.array([np.concatenate([g[rng.integers(len(g),size=len(g))] for g in groups]).mean(axis=0) for _ in range(3000)])
        for i,metric in enumerate(['success','time']): rows.append(dict(condition=cond,metric=metric,estimate=diff[metric].mean(),lower=np.quantile(bs[:,i],.025),upper=np.quantile(bs[:,i],.975)))
    pd.DataFrame(rows).to_csv(OUT/'crossed_intervals.csv',index=False)
if __name__=='__main__': main()
