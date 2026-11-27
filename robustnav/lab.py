"""Exploratory runs, isolated from frozen benchmarks."""
import math
from dataclasses import asdict
from typing import Literal
import numpy as np
from pydantic import BaseModel, Field, model_validator
from .advanced import ADVANCED_KINDS, advanced_scenario, complexity
from .scenarios import KINDS, scenario, Scenario
from .exploratory_maps import EXPLORATORY_KINDS, exploratory_scenario
from .experiment import CONTROLLERS, expert_action, reactive_action, clearance
from .controller import WaypointExpert
from .simulator import Simulator
from .robot import Command
from .world import World
from .geometry import Rect
from .planner import AStarPlanner
from .noise import corrupt

class Settings(BaseModel):
    kind: str = 'hybrid_labyrinth'
    map_seed: int = Field(73000, ge=0, le=999999)
    model_seed: Literal[31,32,33] = 31
    stream: int = Field(31, ge=0, le=999)
    condition: Literal['clean','mild','strong','severe','extreme','custom'] = 'custom'
    sigma: float = Field(.15, ge=0, le=.6)
    dropout: float = Field(.15, ge=0, le=1)
    pattern: Literal['independent','persistent','burst','bias','ablation'] = 'independent'
    bias: float = Field(0,ge=-.6,le=.6)
    disabled: list[int] = Field(default_factory=list,max_length=12)
    time_limit: int = Field(70,ge=10,le=180)
    controllers: list[Literal['expert','reactive','clean_mlp','robust_mlp']] = Field(default_factory=lambda:list(CONTROLLERS),min_length=1,max_length=4)
    custom_map: dict | None = None
    @model_validator(mode='after')
    def validate_lists(self):
        if self.kind not in KINDS+ADVANCED_KINDS+EXPLORATORY_KINDS: raise ValueError('Unknown environment')
        if len(set(self.controllers))!=len(self.controllers) or len(set(self.disabled))!=len(self.disabled) or any(i<0 or i>11 for i in self.disabled): raise ValueError('Invalid controller or sensor index')
        return self

class Batch(BaseModel):
    settings: Settings
    maps: int = Field(3,ge=1,le=5)
    streams: int = Field(1,ge=1,le=3)
    conditions: list[Literal['clean','mild','strong','severe','extreme','custom']] = Field(default_factory=lambda:['clean','strong','extreme'],min_length=1,max_length=5)
    @model_validator(mode='after')
    def limit(self):
        if self.maps*self.streams*len(self.conditions)*len(self.settings.controllers)>60 or len(set(self.conditions))!=len(self.conditions): raise ValueError('Batch limit: 60 unique episodes')
        if self.settings.custom_map and self.maps!=1: raise ValueError('Custom geometry requires one map')
        if self.settings.stream+self.streams>1000 or self.settings.map_seed+self.maps>1000000: raise ValueError('Seed range exceeded')
        return self

class SensorFault:
    def __init__(self,s,seed):
        self.s=s; self.rng=np.random.default_rng(seed); self.fixed=None
    def apply(self,clean):
        s=self.s
        if s.condition!='custom': return corrupt(clean,s.condition,self.rng)
        out=clean.copy(); rays=out[:12]
        if s.pattern=='ablation': rays[:]=1; return out
        rays[:]=np.clip(rays+self.rng.normal(0,s.sigma,12)+(s.bias if s.pattern=='bias' else 0),0,1)
        if s.pattern=='persistent':
            if self.fixed is None: self.fixed=self.rng.random(12)<s.dropout
            missing=self.fixed.copy()
        elif s.pattern=='burst':
            if self.fixed is None: self.fixed=np.zeros(12,dtype=int)
            self.fixed=np.maximum(self.fixed-1,0); self.fixed[(self.fixed==0)&(self.rng.random(12)<s.dropout)]=10
            missing=self.fixed>0
        else: missing=self.rng.random(12)<s.dropout
        missing[s.disabled]=True; rays[missing]=-1
        return out

def make_scenario(s):
    if s.custom_map is None:
        if s.kind in EXPLORATORY_KINDS: return exploratory_scenario(s.kind,s.map_seed)
        return (advanced_scenario if s.kind in ADVANCED_KINDS else scenario)(s.kind,s.map_seed)
    d=s.custom_map
    def pair(key):
        p=tuple(float(v) for v in d[key]); assert len(p)==2 and all(math.isfinite(v) for v in p); return p
    try:
        start,goal=pair('start'),pair('goal'); obs=[]
        if len(d['obstacles'])>40: raise ValueError('At most 40 obstacles')
        for r in d['obstacles']:
            x,y,w,h=(float(r[k]) for k in ('x','y','w','h'))
            if not all(math.isfinite(v) for v in (x,y,w,h)) or min(x,y)<0 or min(w,h)<.1 or x+w>12 or y+h>8: raise ValueError('Obstacle outside map or too small')
            obs.append(Rect(x,y,w,h))
        if math.dist(start,goal)<.5: raise ValueError('Start and goal too close')
        heading=float(d.get('heading',0)); assert math.isfinite(heading)
        world=World('custom',12.,8.,start,goal,tuple(obs),initial_heading=heading)
        if world.collides(*start) or world.collides(*goal): raise ValueError('Start or goal intersects obstacle/boundary')
        path=AStarPlanner(resolution=.12,clearance=.13).plan(world)
        return Scenario(s.map_seed,world,tuple(path),1)
    except (KeyError,TypeError,AssertionError,OverflowError) as exc: raise ValueError('Invalid custom geometry') from exc

def activations(model,obs):
    a=(obs-model.scaler.mean_.astype(np.float32))/model.scaler.scale_.astype(np.float32); layers=[]
    for i,(w,b) in enumerate(zip(model.mlp.coefs_,model.mlp.intercepts_)):
        a=a@w+b
        if i<len(model.mlp.coefs_)-1:
            a=np.maximum(a,0); layers.append(a.tolist())
    return layers

def run(s,policy_loader,trace=True):
    sc=make_scenario(s); runs=[]; noise_seed=s.map_seed*1000+s.stream
    for c in s.controllers:
        sim=Simulator(sc.world,max_steps=s.time_limit*10); tracker=WaypointExpert(sc.path); faults=SensorFault(s,noise_seed)
        model=policy_loader(c,s.model_seed) if c.endswith('mlp') else None; frames=[]; telemetry=[]; minimum=clearance(sc.world,sim.robot)
        while sim.status=='running':
            target=tracker.advance(sim.robot); clean=sim.observe(target); observed=faults.apply(clean); used=clean if c=='expert' else observed
            if c=='expert': a=expert_action(tracker,sim,clean)
            elif c=='reactive': a=reactive_action(observed)
            else: a=Command(*model.predict_one(observed))
            if trace:
                frames.append([sim.robot.x,sim.robot.y,sim.robot.theta,*used[:12].tolist(),a.v,a.omega,sim.traveled,minimum]); telemetry.append(dict(features=used.tolist(),target=target,hidden=activations(model,used) if model else None))
            sim.step(a); minimum=min(minimum,clearance(sc.world,sim.robot))
        out=vars(sim.outcome()); length=sum(math.dist(p,q) for p,q in zip(sc.path,sc.path[1:])); out.update(map_id=sc.map_id,kind=sc.world.name,map_seed=s.map_seed,controller=c,condition=s.condition,seed=noise_seed,reference_length=length,efficiency=min(1.,length/max(sim.traveled,1e-9)) if sim.status=='success' else 0.,min_clearance=0. if sim.status=='collision' else minimum,goal_distance=math.dist((sim.robot.x,sim.robot.y),sc.world.goal))
        if trace: frames.append([sim.robot.x,sim.robot.y,sim.robot.theta,*([None]*12),0.,0.,out['traveled'],out['min_clearance']]); telemetry.append(None)
        runs.append(dict(controller=c,frames=frames,telemetry=telemetry,outcome=out))
    return dict(kind=sc.world.name,map_seed=s.map_seed,map_id=sc.map_id,condition=s.condition,model_seed=s.model_seed,noise_stream=s.stream,noise_seed=noise_seed,dt=.1,world=asdict(sc.world),path=sc.path,complexity=complexity(sc),runs=runs,exploratory=True,settings=s.model_dump())
