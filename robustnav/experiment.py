"""Shared closed-loop engine, demonstration collection, and evaluation metrics."""
import math
import numpy as np
from .controller import WaypointExpert
from .robot import Command
from .simulator import Simulator
from .noise import corrupt
CONTROLLERS=('expert','reactive','clean_mlp','robust_mlp')
MAX_STEPS=700

def expert_action(tracker,sim,obs):
    # Oracle uses clean forward rays for conservative speed near obstacles.
    a=tracker.act(sim.robot)
    front=min(obs[0],obs[1],obs[11])*3
    factor=float(np.clip((front-.18)/.75,.35,1.))
    return Command(a.v*factor,a.omega)

def reactive_action(obs):
    rays=np.where(obs[:12]<0,.30,obs[:12])*3
    distance=float(obs[12])*3; error=float(obs[13])*math.pi
    front=min(rays[0],rays[1],rays[11])
    v=min(.65,1.5*distance)*max(0.,1-abs(error)/.9)
    omega=2.8*error
    if front<.65:
        v*=max(0.,(front-.23)/.42)
        if abs(error)<.45: omega+=1.2*(1 if rays[2]+rays[3]>rays[9]+rays[10] else -1)
    return Command(float(np.clip(v,0,.8)),float(np.clip(omega,-2.4,2.4)))

def clearance(world, robot):
    x,y=robot.x,robot.y
    d=min(x,y,world.width-x,world.height-y)
    for r in world.obstacles: d=min(d, math.hypot(max(r.x-x,0,x-r.right),max(r.y-y,0,y-r.bottom)))
    return d-world.robot_radius

def episode(sc, controller='expert', condition='clean', seed=31, model=None, collect=False, trace=False, ablate=False, max_steps=MAX_STEPS):
    sim=Simulator(sc.world,max_steps=max_steps); tracker=WaypointExpert(sc.path)
    rng=np.random.default_rng(seed); xs=[]; ys=[]; frames=[]
    minimum=clearance(sc.world,sim.robot)
    while sim.status=='running':
        target=tracker.advance(sim.robot)
        clean=sim.observe(target)
        observed=corrupt(clean,condition,rng)
        if ablate: observed[:12]=1
        if controller=='expert': a=expert_action(tracker,sim,clean)
        elif controller=='reactive': a=reactive_action(observed)
        else:
            v,w=model.predict_one(observed); a=Command(v,w)
        if collect: xs.append(clean); ys.append((a.v,a.omega))
        if trace: frames.append([sim.robot.x,sim.robot.y,sim.robot.theta,*observed.tolist(),a.v,a.omega])
        sim.step(a); minimum=min(minimum,clearance(sc.world,sim.robot))
    length=sum(math.dist(p,q) for p,q in zip(sc.path,sc.path[1:]))
    out=vars(sim.outcome()); out.update(map_id=sc.map_id,kind=sc.world.name,map_seed=sc.seed,controller=controller,condition=condition,seed=seed,reference_length=length,efficiency=min(1.,length/max(sim.traveled,1e-9)) if sim.status=='success' else 0.,min_clearance=0. if sim.status=='collision' else minimum,goal_distance=math.dist((sim.robot.x,sim.robot.y),sc.world.goal))
    return out,np.asarray(xs,dtype=np.float32),np.asarray(ys,dtype=np.float32),{'trail':sim.trail,'frames':frames} if trace else None
