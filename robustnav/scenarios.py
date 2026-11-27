"""Seeded benchmark maps; legacy Phase 1 maps remain available."""
from dataclasses import dataclass, asdict
import hashlib, json, math, random
from .world import World
from .geometry import Rect
from .planner import AStarPlanner
KINDS = ('open','corridor','cluttered')
SPLITS = {'development': (1000,100), 'train': (10000,100), 'validation': (20000,20), 'test': (30000,10)}
@dataclass(frozen=True)
class Scenario:
    seed: int
    world: World
    path: tuple
    attempts: int
    @property
    def map_id(self):
        d=asdict(self.world); d.pop('initial_heading')
        return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:20]

def scenario(kind, seed):
    if kind not in KINDS: raise ValueError(kind)
    rng=random.Random(seed)
    planner=AStarPlanner(clearance=.23)
    for attempt in range(1,101):
        start=(rng.uniform(.65,1.55),rng.uniform(.7,7.3))
        goal=(rng.uniform(10.45,11.35),rng.uniform(.7,7.3))
        if rng.random()<.5: start,goal=goal,start
        obstacles=[]
        if kind=='corridor':
            for x,w in [(2.3,2.6),(7.0,2.6)]:
                center=rng.uniform(2.0,6.0); gap=rng.uniform(1.25,2.0)
                lo,hi=center-gap/2,center+gap/2
                obstacles.extend([Rect(x,0,w,lo),Rect(x,hi,w,8-hi)])
        else:
            n=rng.randint(2,4) if kind=='open' else rng.randint(6,10)
            for _ in range(n):
                w=rng.uniform(.65,1.5); h=rng.uniform(.8,2.4)
                obstacles.append(Rect(rng.uniform(1.9,10.1-w),rng.uniform(.2,7.8-h),w,h))
        world=World(kind,12.,8.,start,goal,tuple(obstacles),initial_heading=rng.uniform(-math.pi,math.pi))
        try: path=planner.plan(world)
        except ValueError: continue
        return Scenario(seed,world,tuple(path),attempt)
    raise RuntimeError(f'No feasible map for {kind}/{seed}')

def split_scenarios(split):
    start,n=SPLITS[split]
    return [scenario(kind,start+i*1000+j) for i,kind in enumerate(KINDS) for j in range(n)]
