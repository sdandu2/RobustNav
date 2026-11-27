import math
import numpy as np
import pytest
from robustnav.scenarios import scenario,KINDS,SPLITS
from robustnav.experiment import episode,expert_action,reactive_action
from robustnav.simulator import Simulator
from robustnav.controller import WaypointExpert
from robustnav.robot import Command
from robustnav.planner import AStarPlanner
from robustnav.noise import corrupt
from robustnav.learning import fit_policy

@pytest.mark.parametrize('kind',KINDS)
def test_scenario_diversity_and_safe_route(kind):
    a,b=scenario(kind,1000),scenario(kind,1001)
    assert a==scenario(kind,1000)
    assert a.map_id!=b.map_id and a.world.start!=b.world.start and a.world.obstacles!=b.world.obstacles
    assert Simulator(a.world).robot.theta==a.world.initial_heading
    assert all(AStarPlanner(clearance=.23)._safe_segment(a.world,p,q) for p,q in zip(a.path,a.path[1:]))

def test_disjoint_seed_sets():
    groups=[{base+i*1000+j for i in range(3) for j in range(n)} for base,n in SPLITS.values()]
    assert len(set.union(*groups))==sum(map(len,groups))

@pytest.mark.parametrize('condition,rate',[('mild',.05),('strong',.15)])
def test_noise_contract(condition,rate):
    x=np.full((10000,15),.5,dtype=np.float32); x[:,13]=-.5
    y=corrupt(x,condition,np.random.default_rng(31))
    assert np.array_equal(y,corrupt(x,condition,np.random.default_rng(31)))
    assert np.array_equal(x[:,12:],y[:,12:]) and np.all(x[:,:12]==.5)
    rays=y[:,:12]; assert abs(np.mean(rays==-1)-rate)<.004
    assert np.all((rays==-1)|((rays>=0)&(rays<=1)))
    assert np.array_equal(x,corrupt(x,'clean',np.random.default_rng(31)))

def test_demonstration_alignment_and_replay():
    sc=scenario('corridor',2222)
    row,x,y,_=episode(sc,collect=True)
    assert row['status']=='success' and len(x)==len(y)==row['steps']
    sim=Simulator(sc.world); tracker=WaypointExpert(sc.path)
    for obs,action in zip(x,y):
        target=tracker.advance(sim.robot)
        np.testing.assert_allclose(obs,sim.observe(target),atol=1e-5)
        a=expert_action(tracker,sim,obs)
        np.testing.assert_allclose(action,[a.v,a.omega],atol=1e-6)
        sim.step(a)
    assert sim.status=='success'

def test_nonfinite_command_rejected():
    sim=Simulator(scenario('open',123).world)
    with pytest.raises(ValueError): sim.step(Command(float('nan'),0))

def test_expert_sensor_dependence():
    sc=scenario('open',123); sim=Simulator(sc.world); tracker=WaypointExpert(sc.path)
    sim.robot=type(sim.robot)(*sc.world.start,theta=math.atan2(sc.path[1][1]-sc.path[0][1],sc.path[1][0]-sc.path[0][0]))
    obs=sim.observe(tracker.target); far=obs.copy(); far[:12]=1; near=far.copy(); near[0]=.08
    assert expert_action(tracker,sim,near).v<expert_action(tracker,sim,far).v

def test_policy_inference_matches_sklearn():
    rng=np.random.default_rng(31); x=rng.random((512,15),dtype=np.float32); y=rng.random((512,2),dtype=np.float32)
    for robust in (False,True):
        p=fit_policy(x,y,31,robust,epochs=2,hidden=(8,8)); obs=corrupt(x[:10],'strong',rng)
        np.testing.assert_allclose(np.array([p.predict_one(o) for o in obs]),p.predict(obs),atol=2e-6)
        assert all(0<=v<=.8 and -2.4<=w<=2.4 for v,w in (p.predict_one(o) for o in obs))

def test_expert_noise_invariance():
    sc=scenario('cluttered',3333)
    a=episode(sc,'expert','clean')[0]; b=episode(sc,'expert','strong')[0]
    for key in ('status','steps','traveled','min_clearance'): assert a[key]==b[key]

def test_reactive_missing_rays():
    obs=np.zeros(15); obs[:12]=-1
    a=reactive_action(obs)
    assert math.isfinite(a.v) and math.isfinite(a.omega) and 0<=a.v<=.8 and abs(a.omega)<=2.4
