"""Independent static OOD map suite. Acceptance uses geometry, not policy outcomes."""
from dataclasses import asdict
import math, random
import numpy as np
from .geometry import Rect, wrap_angle
from .world import World
from .planner import AStarPlanner
from .scenarios import Scenario

ADVANCED_KINDS=('complex_corridor','obstacle_formations','extreme_clutter','hybrid_labyrinth')
ADVANCED_SPLITS={'development':(40000,10),'train':(50000,60),'validation':(60000,15),'test':(70000,15),'fresh_test':(80000,15)}
CLEARANCE=.13
# Lower bounds on route tortuosity and cumulative heading changes; upper bound on
# minimum robot-edge clearance. These are design constraints, not measured results.
LIMITS={
 'complex_corridor':(1.65,2.5,.36),
 'obstacle_formations':(1.30,2.0,.36),
 'extreme_clutter':(1.12,1.2,.36),
 'hybrid_labyrinth':(1.50,2.5,.36),
}

def geometry_id(sc):
    import hashlib,json
    w=sc.world
    return hashlib.sha256(json.dumps([w.width,w.height,sorted((r.x,r.y,r.w,r.h) for r in w.obstacles)],sort_keys=True).encode()).hexdigest()[:20]

def complexity(sc):
    w=sc.world; p=np.array(sc.path); delta=np.diff(p,axis=0); lens=np.linalg.norm(delta,axis=1)
    headings=np.arctan2(delta[:,1],delta[:,0]); turns=np.abs((np.diff(headings)+np.pi)%(2*np.pi)-np.pi)
    samples=np.concatenate([np.linspace(a,b,max(2,math.ceil(l/.02)+1)) for a,b,l in zip(p[:-1],p[1:],lens)])
    x,y=samples.T; d=np.minimum.reduce([x,y,w.width-x,w.height-y])
    for r in w.obstacles:
        d=np.minimum(d,np.hypot(np.maximum.reduce([r.x-x,np.zeros_like(x),x-r.right]),np.maximum.reduce([r.y-y,np.zeros_like(y),y-r.bottom])))
    d-=w.robot_radius
    # Exact union area for axis-aligned rectangles, including overlaps.
    edges=sorted({v for r in w.obstacles for v in (r.x,r.right)}); area=0.
    for a,b in zip(edges,edges[1:]):
        intervals=sorted((r.y,r.bottom) for r in w.obstacles if r.x<b and r.right>a)
        end=0.; total=0.
        for lo,hi in intervals:
            total+=max(0.,hi-max(lo,end)); end=max(end,hi)
        area+=(b-a)*total
    return {'obstacle_count':len(w.obstacles),'obstacle_density':area/(w.width*w.height),'route_length':float(lens.sum()),'tortuosity':float(lens.sum()/math.dist(w.start,w.goal)),'turn_count':int(np.sum(turns>=math.pi/6)),'turn_radians':float(turns.sum()),'min_route_clearance':float(d.min()),'constrained_route_fraction':float(np.mean(d<.35))}

def accepted(kind,m):
    t,a,c=LIMITS[kind]
    return m['tortuosity']>=t and m['turn_radians']>=a and CLEARANCE-.002<=m['min_route_clearance']<=c and m['obstacle_density']>=(.25 if kind=='extreme_clutter' else .10)

def advanced_scenario(kind,seed):
    if kind not in ADVANCED_KINDS: raise ValueError(kind)
    rng=random.Random(seed); planner=AStarPlanner(resolution=.12,clearance=CLEARANCE)
    for attempt in range(1,161):
        obs=[]
        start=(rng.uniform(.6,1.1),rng.uniform(.7,7.3)); goal=(rng.uniform(10.9,11.4),rng.uniform(.7,7.3))
        def wall(x,gap_center,gap,width):
            lo,hi=gap_center-gap/2,gap_center+gap/2
            obs.extend([Rect(x,0,width,lo),Rect(x,hi,width,8-hi)])
        if kind in ('complex_corridor','hybrid_labyrinth'):
            flip=rng.choice([0,1]); centers=[1.1,6.9,1.1] if not flip else [6.9,1.1,6.9]
            for i,center in enumerate(centers):
                wall(2.25+i*3.35+rng.uniform(-.15,.15),center+rng.uniform(-.22,.22),rng.uniform(.82,1.12),rng.uniform(.65,1.05))
            if kind=='hybrid_labyrinth':
                for x,cy in [(3.7,4.),(7.05,4.)]:
                    obs.append(Rect(x+rng.uniform(-.15,.15),cy+rng.uniform(-.5,.5),rng.uniform(.65,1.1),rng.uniform(1.0,1.6)))
                obs.extend([Rect(.0,3.6,.38,.8),Rect(11.62,3.3,.38,1.1)])
        elif kind=='obstacle_formations':
            # U opens left; start inside, destination on the other side of closed end.
            x=rng.uniform(2.0,2.5); y=rng.uniform(1.2,2.0); w=rng.uniform(3.2,4.0); h=rng.uniform(3.8,4.6); thick=rng.uniform(.5,.8)
            obs.extend([Rect(x,y,w,thick),Rect(x,y+h-thick,w,thick),Rect(x+w-thick,y+thick,thick,h-2*thick)])
            start=(x+w-thick-1.0,y+h/2+rng.uniform(-.3,.3)); goal=(11.1,rng.uniform(2.8,5.2))
            wall(8.0,rng.choice([1.2,6.8])+rng.uniform(-.2,.2),rng.uniform(.9,1.3),.8)
        else:
            # Staggered blocks; force a winding route through dense fields.
            for i in range(4):
                x=1.8+i*2.25+rng.uniform(-.15,.15)
                for j in range(3):
                    y=.25+j*2.55+rng.uniform(-.18,.18)+(0.25 if i%2 else 0)
                    obs.append(Rect(x,y,rng.uniform(1.20,1.65),rng.uniform(1.55,1.85)))
        if rng.random()<.5: start,goal=goal,start
        # Vertical reflection adds orientation diversity without changing physical scale.
        if rng.random()<.5:
            obs=[Rect(r.x,8-r.bottom,r.w,r.h) for r in obs]; start=(start[0],8-start[1]); goal=(goal[0],8-goal[1])
        w=World(kind,12.,8.,start,goal,tuple(obs),initial_heading=rng.uniform(-math.pi,math.pi))
        try: path=planner.plan(w)
        except ValueError: continue
        sc=Scenario(seed,w,tuple(path),attempt)
        if accepted(kind,complexity(sc)): return sc
    raise RuntimeError(f'No geometry-qualified map {kind}/{seed}')

def tasks(split):
    base,n=ADVANCED_SPLITS[split]
    return [(k,base+i*1000+j) for i,k in enumerate(ADVANCED_KINDS) for j in range(n)]
