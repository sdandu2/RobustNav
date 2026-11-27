"""Measure policy sensitivity to replacing all twelve validation rays with constants."""
from pathlib import Path
import json, joblib
import numpy as np

def main():
    x=np.load('data/validation.npz'); results=[]
    for c in ('clean_mlp','robust_mlp'):
        p=joblib.load(f'models/{c}_31.joblib'); a=p.predict(x['x']); obs=x['x'].copy(); obs[:,:12]=1; b=p.predict(obs)
        results.append({'controller':c,'mean_abs_action_change':np.mean(abs(a-b),axis=0).tolist(),'mse_original':np.mean((a-x['y'])**2,axis=0).tolist(),'mse_constant_rays':np.mean((b-x['y'])**2,axis=0).tolist()})
    Path('reports/ablation_actions.json').write_text(json.dumps(results,indent=2)); print(results)
if __name__=='__main__': main()
