import numpy as np
from scripts.model_audit_predictions import stats
from scripts.model_audit_crossed import SEEDS,STREAMS,CONDITIONS
from robustnav.noise import corrupt

def test_metrics_exact():
    a=np.array([0.,1.,2.]); r=stats(a,a); assert r['rmse']==0 and r['r2']==1 and r['mae']==0

def test_metrics_residual_bias():
    a=np.array([0.,1.,2.]); r=stats(a,a+1); assert r['rmse']==1 and r['bias']==1 and r['mae']==1

def test_constant_target_r2_not_defined():
    assert stats(np.zeros(3),np.ones(3))['r2'] is None

def test_crossed_seed_design():
    assert not set(SEEDS)&set(STREAMS); assert len({(a,b,c) for a in SEEDS for b in STREAMS for c in CONDITIONS})==18

def test_noise_does_not_corrupt_waypoint_features():
    a=np.full((100,15),.5,dtype=np.float32); b=corrupt(a,'extreme',np.random.default_rng(101)); assert np.array_equal(a[:,12:],b[:,12:]) and np.any(b[:,:12]==-1)
