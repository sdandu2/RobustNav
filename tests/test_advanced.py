import numpy as np
import pytest
from robustnav.advanced import ADVANCED_KINDS,ADVANCED_SPLITS,advanced_scenario,complexity,accepted,geometry_id,CLEARANCE,tasks
from robustnav.planner import AStarPlanner
from robustnav.noise import CONDITIONS,STRESS_CONDITIONS,corrupt
from robustnav.experiment import episode

@pytest.mark.parametrize('kind',ADVANCED_KINDS)
def test_advanced_geometry(kind):
    index=ADVANCED_KINDS.index(kind); seed=40000+index*1000
    a,b=advanced_scenario(kind,seed),advanced_scenario(kind,seed+1)
    assert a==advanced_scenario(kind,seed)
    assert geometry_id(a)!=geometry_id(b)
    assert accepted(kind,complexity(a))
    assert all(AStarPlanner(resolution=.12,clearance=CLEARANCE)._safe_segment(a.world,p,q) for p,q in zip(a.path,a.path[1:]))
    assert all(r.x>=-1e-9 and r.y>=-1e-9 and r.right<=12+1e-9 and r.bottom<=8+1e-9 for r in a.world.obstacles)
    assert episode(a)[0]['status']=='success'

@pytest.mark.parametrize('condition,rate',[('severe',.30),('extreme',.50)])
def test_stress_noise(condition,rate):
    x=np.full((10000,15),.5,dtype=np.float32)
    y=corrupt(x,condition,np.random.default_rng(31))
    assert np.array_equal(y,corrupt(x,condition,np.random.default_rng(31)))
    assert np.array_equal(x[:,12:],y[:,12:]) and np.all(x==.5)
    assert abs(np.mean(y[:,:12]==-1)-rate)<.006
    assert np.all((y[:,:12]==-1)|((y[:,:12]>=0)&(y[:,:12]<=1)))

def test_splits_and_legacy_conditions():
    groups=[{s for k,s in tasks(split)} for split in ADVANCED_SPLITS]
    assert len(set.union(*groups))==sum(map(len,groups))
    assert len(tasks('test'))==60 and len(tasks('development'))==40
    assert tuple(CONDITIONS)==('clean','mild','strong') and len(STRESS_CONDITIONS)==5
    assert min(set.union(*groups))>=40000
