"""Post-hoc constant-ray diagnostic on all 60 advanced maps, model seed 31."""
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from robustnav.advanced import advanced_scenario,tasks
from robustnav.experiment import episode
from scripts.run_advanced import model,write_csv,OUT

def replay(task):
    k,s=task; sc=advanced_scenario(k,s); rows=[]
    for c in ('clean_mlp','robust_mlp'):
        row,_,_,_=episode(sc,c,'clean',s*1000+31,model(c,31,'v1'),ablate=True); rows.append({**row,'model_seed':31,'ablate':True})
    return rows

def main():
    with ProcessPoolExecutor(max_workers=4) as p: rows=[r for group in p.map(replay,tasks('test')) for r in group]
    write_csv(OUT/'constant_ray_ablation.csv',rows)
    print(pd.DataFrame(rows).groupby('controller').agg(episodes=('status','size'),success=('status',lambda s:(s=='success').sum()),mean_time=('elapsed_seconds','mean')).to_string())
if __name__=='__main__': main()
