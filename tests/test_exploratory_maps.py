import json
import math
from collections import Counter
import pytest
from fastapi.testclient import TestClient
from robustnav.exploratory_maps import EXPLORATORY_KINDS, exploratory_scenario, exploratory_tasks
from robustnav.advanced import complexity, geometry_id
from robustnav.webapp import app, ROOT
from robustnav.lab import Settings, make_scenario

client=TestClient(app)

def test_expanded_catalog_and_geometry():
    data=client.get('/api/catalog').json()
    assert len(data['maps'])==90 and len(data['families'])==7
    rows=data['exploratory_maps']; assert len(rows)==60
    assert Counter(r['kind'] for r in rows)=={k:10 for k in EXPLORATORY_KINDS}
    assert set(data['exploratory_families'])==set(EXPLORATORY_KINDS)
    seen=set(); geometry=set()
    assert [(r['kind'],r['seed']) for r in rows]==exploratory_tasks()
    for r in rows:
        sc=exploratory_scenario(r['kind'],r['seed']); w=sc.world
        assert sc.map_id==r['map_id'] and sc.map_id not in seen
        assert geometry_id(sc) not in geometry
        seen.add(sc.map_id); geometry.add(geometry_id(sc))
        assert sc.path[0]==w.start and sc.path[-1]==w.goal
        assert not w.collides(*w.start) and not w.collides(*w.goal)
        assert complexity(sc)['min_route_clearance']>=.128
        assert all(o.w>0 and o.h>0 and o.x>=0 and o.y>=-1e-10 and o.right<=12+1e-10 and o.bottom<=8+1e-10 for o in w.obstacles)
    assert not seen.intersection(m['map_id'] for m in data['maps'])

@pytest.mark.parametrize('index',range(len(EXPLORATORY_KINDS)))
def test_exploratory_run_real_controllers(index):
    kind=EXPLORATORY_KINDS[index]; seed=90000+index*1000
    q=dict(kind=kind,map_seed=seed,condition='extreme',controllers=['expert','reactive','clean_mlp','robust_mlp'],time_limit=70)
    r=client.post('/api/lab/run',json=q); assert r.status_code==200,r.text[:300]
    data=r.json(); assert data['exploratory'] and data['kind']==kind
    assert data['map_id']==exploratory_scenario(kind,seed).map_id
    assert len(data['runs'])==4
    for run in data['runs']:
        o=run['outcome']; assert o['status'] in ('success','collision','timeout')
        assert len(run['frames'])==o['steps']+1 and len(run['telemetry'])==len(run['frames'])
        assert all(math.isfinite(o[k]) for k in ['traveled','elapsed_seconds','min_clearance','goal_distance'])
    assert data['map_id']!=make_scenario(Settings(kind=kind,map_seed=seed+1)).map_id

def test_exploratory_batch():
    q=dict(kind='four_rooms',map_seed=92000,controllers=['robust_mlp'],time_limit=10)
    r=client.post('/api/lab/batch',json=dict(settings=q,maps=2,streams=1,conditions=['clean','extreme']))
    assert r.status_code==200 and len(r.json()['rows'])==4 and r.json()['exploratory']
    assert len({row['map_id'] for row in r.json()['rows']})==2
