"""Train paired policies and evaluate on validation environments only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json, joblib
import numpy as np
from robustnav.learning import fit_policy
from robustnav.scenarios import split_scenarios
from robustnav.experiment import episode
from robustnav.noise import corrupt

SEEDS=(31,32,33)
def fit(task):
    seed,robust,epochs,hidden=task
    train=np.load('data/train.npz'); val=np.load('data/validation.npz')
    p=fit_policy(train['x'],train['y'],seed,robust,epochs,hidden)
    name='robust_mlp' if robust else 'clean_mlp'
    path=Path(f'models/{name}_{seed}.joblib'); joblib.dump(p,path)
    metrics={c:np.mean((p.predict(corrupt(val['x'],c,np.random.default_rng(123)))-val['y'])**2,axis=0).tolist() for c in ('clean','mild','strong')}
    print(name,seed,'validation MSE',metrics,flush=True)
    return {'controller':name,'seed':seed,'mse':metrics,'loss_curve':p.mlp.loss_curve_,'epochs':epochs,'hidden':hidden}

def main():
    Path('models').mkdir(exist_ok=True)
    tasks=[(seed,r,45,(64,64)) for seed in SEEDS for r in (False,True)]
    with ProcessPoolExecutor(max_workers=4) as pool: results=list(pool.map(fit,tasks))
    Path('reports/training.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__': main()
