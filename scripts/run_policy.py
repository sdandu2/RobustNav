"""Run one learned or baseline controller on a reproducible scenario."""
import argparse, json
from pathlib import Path
import joblib
from robustnav.scenarios import scenario,KINDS
from robustnav.experiment import episode,CONTROLLERS
from robustnav.noise import STRESS_CONDITIONS
from robustnav.advanced import ADVANCED_KINDS, advanced_scenario

def main():
    p=argparse.ArgumentParser(); p.add_argument('--map',choices=KINDS+ADVANCED_KINDS,default='corridor'); p.add_argument('--map-seed',type=int,default=2222); p.add_argument('--seed',type=int,choices=(31,32,33),default=31); p.add_argument('--controller',choices=CONTROLLERS,default='robust_mlp'); p.add_argument('--condition',choices=STRESS_CONDITIONS,default='strong'); p.add_argument('--save-trace',action='store_true'); a=p.parse_args()
    sc=(advanced_scenario if a.map in ADVANCED_KINDS else scenario)(a.map,a.map_seed); model=joblib.load(f'models/{a.controller}_{a.seed}.joblib') if a.controller.endswith('mlp') else None
    row,_,_,trace=episode(sc,a.controller,a.condition,a.map_seed*1000+a.seed,model,trace=a.save_trace)
    print(json.dumps(row,indent=2))
    if a.save_trace:
        d=Path('reports/demo'); d.mkdir(exist_ok=True); (d/f'{a.map}_{a.map_seed}_{a.controller}_{a.condition}_{a.seed}.json').write_text(json.dumps({'outcome':row,'trace':trace}))
if __name__=='__main__': main()
