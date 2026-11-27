"""Replay seed-31 training in memory with checkpoints; never overwrite frozen models."""
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from robustnav.learning import Policy
from robustnav.noise import corrupt
OUT=Path('reports/model_audit')
def main():
    tr=np.load('data/train.npz'); va=np.load('data/validation.npz'); x,y=tr['x'],tr['y']; scale=np.array([.8,2.4],dtype=np.float32); rows=[]; checks=[]
    datasets={'train_clean':(x,y),'validation_clean':(va['x'],va['y']),'validation_strong':(corrupt(va['x'],'strong',np.random.default_rng(606)),va['y'])}
    for c in ('clean_mlp','robust_mlp'):
        rng=np.random.default_rng(31); scaler=StandardScaler().fit(x); model=MLPRegressor(hidden_layer_sizes=(64,64),activation='relu',solver='adam',batch_size=256,learning_rate_init=.001,random_state=31,shuffle=False); normalized=(y/scale).astype(np.float32)
        for ep in range(1,46):
            idx=rng.permutation(len(x)); batch=x[idx].copy(); nr=np.random.default_rng(int(rng.integers(2**32)))
            if c=='robust_mlp':
                groups=nr.integers(0,3,len(batch))
                for i,cond in enumerate(('mild','strong'),1):
                    mask=groups==i; batch[mask]=corrupt(batch[mask],cond,nr)
            model.partial_fit(scaler.transform(batch).astype(np.float32),normalized[idx]); p=Policy(scaler,model)
            if ep==1 or ep%5==0:
                for name,(a,b) in datasets.items():
                    e=(p.predict(a)-b)/scale
                    rows.append(dict(controller=c,epoch=ep,split=name,normalized_rmse=float(np.sqrt(np.mean(e**2)))))
        frozen=joblib.load(f'models/{c}_31.joblib'); diff=float(np.max(abs(frozen.predict(va['x'])-p.predict(va['x'])))); checks.append(dict(controller=c,model_seed=31,max_abs_prediction_difference=diff,match=diff<=1e-5)); print(c,'replay max difference',diff,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'learning_curves.csv',index=False); pd.DataFrame(checks).to_csv(OUT/'learning_replay_check.csv',index=False)
if __name__=='__main__': main()
