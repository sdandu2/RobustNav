"""Frozen-policy prediction diagnostics; no fitting or test-based model selection."""
from pathlib import Path
import json, time, platform
import joblib, numpy as np, pandas as pd
from robustnav.noise import corrupt, STRESS_CONDITIONS
OUT=Path('reports/model_audit')
MODELS=('clean_mlp','robust_mlp'); SEEDS=(31,32,33); STREAMS=(101,202,303,404,505)
OUTPUTS=('linear','angular')

def stats(y,p):
    e=p-y; mse=np.mean(e**2); den=np.sum((y-y.mean())**2)
    return dict(n=len(y),mse=float(mse),rmse=float(np.sqrt(mse)),mae=float(np.mean(abs(e))),bias=float(e.mean()),p95_abs=float(np.quantile(abs(e),.95)),r2=float(1-np.sum(e**2)/den) if den>0 else None)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    val=np.load('data/validation.npz'); train=np.load('data/train.npz'); x,y=val['x'],val['y']; assert not set(train['map_id'])&set(val['map_id'])
    rows=[]; maneuvers=[]; perm=[]; residuals=[]; inventory=[]
    for c in MODELS:
        for seed in SEEDS:
            path=Path(f'models/{c}_{seed}.joblib'); model=joblib.load(path)
            n=sum(a.size for a in model.mlp.coefs_+model.mlp.intercepts_)
            inventory.append(dict(controller=c,model_seed=seed,parameters=n,file_bytes=path.stat().st_size))
            ptrain=model.predict(train['x']); assert np.isfinite(ptrain).all()
            for j,out in enumerate(OUTPUTS): rows.append(dict(controller=c,model_seed=seed,split='train',condition='clean',stream=0,output=out,**stats(train['y'][:,j],ptrain[:,j])))
            for cond in STRESS_CONDITIONS:
                for stream in ((0,) if cond=='clean' else STREAMS):
                    obs=corrupt(x,cond,np.random.default_rng(stream)); pred=model.predict(obs)
                    assert np.isfinite(pred).all() and np.all((pred[:,0]>=0)&(pred[:,0]<=.8)&(abs(pred[:,1])<=2.4))
                    for j,out in enumerate(OUTPUTS):
                        rows.append(dict(controller=c,model_seed=seed,split='validation',condition=cond,stream=stream,output=out,**stats(y[:,j],pred[:,j])))
                        for name,mask in [('straight',abs(y[:,1])<.15),('moderate_turn',(abs(y[:,1])>=.15)&(abs(y[:,1])<1)),('sharp_turn',abs(y[:,1])>=1)]:
                            maneuvers.append(dict(controller=c,model_seed=seed,condition=cond,stream=stream,output=out,maneuver=name,**stats(y[mask,j],pred[mask,j])))
                        if seed==31 and (cond=='clean' or stream==101):
                            residuals.extend(dict(controller=c,condition=cond,output=out,actual=float(a),predicted=float(b)) for a,b in zip(y[:,j],pred[:,j]))
            # Clean observation permutation: shared row permutation within each feature group, preserves within-group correlations.
            base=model.predict(x)
            for stream in STREAMS:
                order=np.random.default_rng(stream).permutation(len(x))
                for group,ix in [('rays',slice(0,12)),('waypoint_distance',slice(12,13)),('waypoint_heading',slice(13,14)),('current_speed',slice(14,15))]:
                    z=x.copy(); z[:,ix]=x[order,ix]; p=model.predict(z)
                    for j,out in enumerate(OUTPUTS): perm.append(dict(controller=c,model_seed=seed,stream=stream,group=group,output=out,delta_mse=float(np.mean((p[:,j]-y[:,j])**2)-np.mean((base[:,j]-y[:,j])**2))))
    for name,data in [('prediction_metrics',rows),('maneuver_metrics',maneuvers),('permutation',perm),('residuals_seed31',residuals),('model_inventory',inventory)]: pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False)
    d=pd.DataFrame(rows); print(d[d.split=='validation'].groupby(['controller','condition','output'])[['rmse','mae','r2']].mean().round(5).to_string())
    print(pd.DataFrame(perm).groupby(['controller','group','output']).delta_mse.mean().to_string())
if __name__=='__main__': main()
