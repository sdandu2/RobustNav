"""Post-hoc horizon sensitivity only; does not alter primary benchmark."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from robustnav.advanced import advanced_scenario
from robustnav.experiment import episode
from scripts.run_advanced import model,write_csv,OUT

def replay(r):
    sc=advanced_scenario(r['kind'],r['map_seed']); row,_,_,_=episode(sc,'clean_mlp',r['condition'],r['noise_seed'],model('clean_mlp',r['seed'],'v1'),max_steps=1400)
    return {**row,'model_seed':r['seed'],'original_goal_distance':r['goal_distance'],'original_steps':r['steps'],'diagnostic_max_steps':1400}

def main():
    d=pd.read_csv(OUT/'test_v1.csv'); failed=d[(d.controller=='clean_mlp')&(d.status=='timeout')]
    with ProcessPoolExecutor(max_workers=4) as p: rows=list(p.map(replay,failed.to_dict('records')))
    write_csv(OUT/'timeout_diagnostic.csv',rows)
    print(pd.DataFrame(rows).groupby('condition').agg(episodes=('status','size'),success=('status',lambda s:(s=='success').sum()),mean_time=('elapsed_seconds','mean')).to_string())
if __name__=='__main__': main()
