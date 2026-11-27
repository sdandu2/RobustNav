"""Corruption of normalized sensor channels only."""
import numpy as np
CONDITIONS={'clean':(0.,0.),'mild':(.05,.05),'strong':(.15,.15)}
STRESS_CONDITIONS={**CONDITIONS, 'severe':(.25,.30), 'extreme':(.35,.50)}
def corrupt(obs, condition, rng):
    sigma,drop=STRESS_CONDITIONS[condition]
    out=np.array(obs,dtype=np.float32,copy=True)
    if condition=='clean': return out
    rays=out[..., :12]
    rays[:]=np.clip(rays+rng.normal(0,sigma,rays.shape),0,1)
    rays[rng.random(rays.shape)<drop]=-1
    return out
