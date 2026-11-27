"""Equal-budget clean and corrupted behavior cloning with scikit-learn."""
from dataclasses import dataclass
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from .noise import corrupt

@dataclass
class Policy:
    scaler: object
    mlp: object
    def predict_one(self, obs):
        a=(obs-self.scaler.mean_.astype(np.float32))/self.scaler.scale_.astype(np.float32)
        for i,(w,b) in enumerate(zip(self.mlp.coefs_,self.mlp.intercepts_)):
            a=a@w+b
            if i<len(self.mlp.coefs_)-1: a=np.maximum(a,0)
        return float(np.clip(a[0]*.8,0,.8)),float(np.clip(a[1]*2.4,-2.4,2.4))
    def predict(self, x):
        return np.clip(self.mlp.predict(self.scaler.transform(x))*[.8,2.4],[0,-2.4],[.8,2.4])

def fit_policy(x,y,seed=31,robust=False,epochs=45,hidden=(64,64)):
    rng=np.random.default_rng(seed)
    scaler=StandardScaler().fit(x)
    model=MLPRegressor(hidden_layer_sizes=hidden,activation='relu',solver='adam',batch_size=256,learning_rate_init=.001,random_state=seed,shuffle=False)
    y=(y/np.array([.8,2.4],dtype=np.float32)).astype(np.float32)
    # Same rows and number of optimizer passes for both models. Resample noise per epoch.
    for _ in range(epochs):
        idx=rng.permutation(len(x)); batch=x[idx].copy()
        if robust:
            noise_rng=np.random.default_rng(int(rng.integers(2**32)))
            groups=noise_rng.integers(0,3,len(batch))
            for i,condition in enumerate(('mild','strong'),1):
                mask=groups==i; batch[mask]=corrupt(batch[mask],condition,noise_rng)
        else: rng.integers(2**32) # identical permutation RNG stream
        model.partial_fit(scaler.transform(batch).astype(np.float32),y[idx])
    return Policy(scaler,model)
