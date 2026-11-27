"""Seeded exploratory layouts, deliberately separate from frozen research maps."""
import math
import random
from .geometry import Rect
from .world import World
from .planner import AStarPlanner
from .scenarios import Scenario
from .advanced import complexity

EXPLORATORY_KINDS = ('warehouse_aisles','slalom_course','four_rooms','precision_gates','double_switchback','central_island')
DESCRIPTIONS = {
    'warehouse_aisles': 'Long storage racks with cross-aisles and alternating access points.',
    'slalom_course': 'Alternating staggered barriers that demand repeated steering corrections.',
    'four_rooms': 'Four connected rooms with offset doorways.',
    'precision_gates': 'Five walls with narrow, staggered openings.',
    'double_switchback': 'Opposing U-shaped barriers with a winding route.',
    'central_island': 'A large central island with staggered perimeter obstacles.'
}

def exploratory_scenario(kind, seed):
    if kind not in EXPLORATORY_KINDS:
        raise ValueError(f'Unknown exploratory environment: {kind}')
    rng = random.Random(seed)
    planner = AStarPlanner(resolution=.12, clearance=.13)
    for attempt in range(1,81):
        obs=[]
        start=(rng.uniform(.7,1.1),rng.uniform(.7,7.3))
        goal=(rng.uniform(10.9,11.3),rng.uniform(.7,7.3))
        def rect(x,y,w,h):
            obs.append(Rect(x,y,w,h))
        def gate(x,center,gap,w):
            lo,hi=center-gap/2,center+gap/2
            rect(x,0,w,lo); rect(x,hi,w,8-hi)
        if kind=='warehouse_aisles':
            for j in range(3):
                y=1.45+j*2.05+rng.uniform(-.13,.13)
                for x in (2.0,7.0):
                    rect(x+rng.uniform(-.12,.12),y,rng.uniform(2.9,3.35),rng.uniform(.63,.9))
            start=(.85,rng.uniform(1,2)); goal=(11.1,rng.uniform(6,7))
        elif kind=='slalom_course':
            for i in range(5):
                x=2+i*1.75+rng.uniform(-.12,.12)
                h=rng.uniform(4.1,5.1)
                rect(x,0 if i%2==0 else 8-h,rng.uniform(.48,.68),h)
            start=(.85,rng.uniform(1,3)); goal=(11.15,rng.uniform(5,7))
        elif kind=='four_rooms':
            x=rng.uniform(5.6,6.1); y=rng.uniform(3.6,4.1); t=.42
            # Vertical partition with two doors, horizontal partition with offset doors.
            gate(x,rng.uniform(1.35,2),rng.uniform(1.05,1.3),t)
            # Replace the upper solid wall with two pieces around a second doorway.
            upper=obs.pop(); lo=rng.uniform(5.5,5.9); hi=lo+rng.uniform(1.0,1.25)
            rect(x,upper.y,t,lo-upper.y); rect(x,hi,t,8-hi)
            left=rng.uniform(1.4,2.1); right=rng.uniform(8.6,9.2); gap=1.15
            rect(0,y,left,t); rect(left+gap,y,x-left-gap,t)
            rect(x+t,y,right-x-t,t); rect(right+gap,y,12-right-gap,t)
            start=(rng.uniform(.7,1.2),rng.uniform(.7,1.1)); goal=(rng.uniform(10.7,11.2),rng.uniform(6.7,7.2))
        elif kind=='precision_gates':
            for i in range(5):
                gate(1.7+i*2.0+rng.uniform(-.10,.10), (2.0 if i%2==0 else 5.9)+rng.uniform(-.25,.25),rng.uniform(.85,1.03),rng.uniform(.35,.55))
            start=(.8,rng.uniform(1.4,3)); goal=(11.2,rng.uniform(4.5,6.7))
        elif kind=='double_switchback':
            for i in range(2):
                x=2.0+i*5.0+rng.uniform(-.15,.15); y=1.0+rng.uniform(-.12,.12); w=3.0; h=5.8; t=.48
                rect(x,y,w,t); rect(x,y+h-t,w,t)
                rect(x+w-t if i==0 else x,y+t,t,h-2*t)
            start=(3.7,4+rng.uniform(-.3,.3)); goal=(8.3,4+rng.uniform(-.3,.3))
        else:
            rect(4.1+rng.uniform(-.15,.15),2.25+rng.uniform(-.15,.15),rng.uniform(3.5,3.9),rng.uniform(3.25,3.6))
            for x,y in [(2.0,.1),(2.3,5.9),(8.8,.2),(9.0,5.75)]:
                rect(x+rng.uniform(-.12,.12),max(0,y+rng.uniform(-.1,.1)),rng.uniform(.8,1.3),rng.uniform(1.25,1.65))
            start=(.85,rng.uniform(3.3,4.7)); goal=(11.15,rng.uniform(3.3,4.7))
        if rng.random()<.5:
            start,goal=goal,start
        if rng.random()<.5:
            obs=[Rect(r.x,8-r.bottom,r.w,r.h) for r in obs]
            start=(start[0],8-start[1]); goal=(goal[0],8-goal[1])
        if any(r.w<=0 or r.h<=0 or r.x<0 or r.y<-1e-10 or r.right>12+1e-10 or r.bottom>8+1e-10 for r in obs):
            continue
        world=World(kind,12.,8.,start,goal,tuple(obs),initial_heading=rng.uniform(-math.pi,math.pi))
        try: path=planner.plan(world)
        except ValueError: continue
        sc=Scenario(seed,world,tuple(path),attempt)
        m=complexity(sc)
        if m['min_route_clearance']>=.128 and (kind=='warehouse_aisles' or m['turn_count']>=1):
            return sc
    raise RuntimeError(f'No feasible exploratory map {kind}/{seed}')

def exploratory_tasks():
    return [(kind,90000+i*1000+j) for i,kind in enumerate(EXPLORATORY_KINDS) for j in range(10)]
