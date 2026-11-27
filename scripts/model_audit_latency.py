"""Measure warm single-observation inference on the current host (not simulator time)."""
import time,platform,joblib,numpy as np,pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
OUT=Path('reports/model_audit')
def main():
    x=np.load('data/validation.npz')['x']; rows=[]
    with threadpool_limits(limits=1):
        for c in ('clean_mlp','robust_mlp'):
            for seed in (31,32,33):
                m=joblib.load(f'models/{c}_{seed}.joblib'); obs=x[:3000]; expected=m.predict(obs); actual=np.asarray([m.predict_one(a) for a in obs]); diff=float(abs(expected-actual).max()); assert diff<1e-5
                for a in obs[:200]: m.predict_one(a)
                samples=[]
                for a in obs:
                    t=time.perf_counter_ns(); m.predict_one(a); samples.append((time.perf_counter_ns()-t)/1000)
                rows.append(dict(controller=c,model_seed=seed,n=len(samples),median_us=float(np.median(samples)),p95_us=float(np.quantile(samples,.95)),p99_us=float(np.quantile(samples,.99)),max_batch_single_difference=diff,platform=platform.platform(),python=platform.python_version()))
    pd.DataFrame(rows).to_csv(OUT/'inference_latency.csv',index=False); print(pd.DataFrame(rows).drop(columns=['platform','python']).to_string(index=False))
if __name__=='__main__': main()
