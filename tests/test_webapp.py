import math
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from robustnav.webapp import app,comparison,ROOT
from robustnav.advanced import advanced_scenario
from robustnav.robot import RobotState
from robustnav.sensors import normalized
client=TestClient(app)

# Frozen references were produced on Linux. Floating-point BLAS, libm and
# interpreter differences may accumulate in continuous robot coordinates.
# Unrounded clearance and goal distance retain a 1 micrometer tolerance.
# Simulator.outcome() rounds traveled to 4 decimals (0.0001 m). Allow
# adjacent reported distance bins across platforms, plus a tiny float
# representation allowance. Do not apply this to unrounded measurements.
DISTANCE_ATOL_M = 1e-6
TRAVELED_ATOL_M = 1e-4 + 1e-12
TIME_ATOL_S = 1e-9

def compare_continuous(out, expected, controller):
    errors = []
    for key in ('traveled', 'elapsed_seconds', 'min_clearance', 'goal_distance'):
        actual, reference = float(out[key]), float(expected[key])
        tol = {'elapsed_seconds': TIME_ATOL_S, 'traveled': TRAVELED_ATOL_M}.get(key, DISTANCE_ATOL_M)
        delta = abs(actual-reference)
        if not (math.isfinite(actual) and math.isfinite(reference) and delta <= tol):
            errors.append(f'{controller}.{key}: actual={actual:.17g}, reference={reference:.17g}, absolute error={delta:.3g}, limit={tol:.3g}')
    return errors

def test_catalog_and_static_files():
    r=client.get('/api/catalog').json(); assert len(r['maps'])==90 and len(r['families'])==7 and len(r['conditions'])==5
    assert len({m['map_id'] for m in r['maps']})==90
    assert client.get('/').status_code==200 and client.get('/static/app.js').status_code==200
    assert client.get('/api/compare?kind=bad').status_code==422
    assert client.get('/api/compare?model_seed=1').status_code==422
    assert client.get('/api/compare?map_seed=-1').status_code==422
    assert client.get('/research-files/../models/clean_mlp_31.joblib').status_code==404

@pytest.mark.parametrize('kind,seed,condition',[('open',30000,'clean'),('corridor',31000,'mild'),('cluttered',32000,'strong'),('complex_corridor',70000,'severe'),('obstacle_formations',71000,'extreme'),('extreme_clutter',72000,'strong'),('hybrid_labyrinth',73000,'extreme')])
def test_comparison_matches_frozen_benchmark(kind,seed,condition):
    r=client.get('/api/compare',params=dict(kind=kind,map_seed=seed,condition=condition,model_seed=31,stream=31)); assert r.status_code==200
    data=r.json(); advanced=seed>=70000
    df=pd.read_csv(ROOT/('reports/advanced/test_v1.csv' if advanced else 'reports/test.csv')); df=df[(df.map_seed==seed)&(df.condition==condition)&(df.seed==31)]
    assert len(data['runs'])==4 and len(df)==4 and data['dt']==.1
    errors=[]
    for run in data['runs']:
        out=run['outcome']; expected=df[df.controller==run['controller']].iloc[0]; frames=run['frames']; assert len(frames)==out['steps']+1
        assert out['status']==expected.status and out['steps']==expected.steps and out['map_id']==expected.map_id
        errors.extend(compare_continuous(out, expected, run['controller']))
        assert frames[-1][3:15]==[None]*12 and frames[-1][17]==out['traveled'] and frames[-1][18]==out['min_clearance']
        assert frames[0][:2]==data['world']['start']
        assert all(0<=f[15]<=.800001 and abs(f[16])<=2.400001 for f in frames[:-1]); assert all(v==-1 or 0<=v<=1 for f in frames[:-1] for v in f[3:15])
        assert all(b[17]>=a[17]-1e-4 for a,b in zip(frames,frames[1:]))
    assert not errors, '\n'.join(errors)

def test_oracle_and_corrupted_rays():
    d=comparison('hybrid_labyrinth',73000,'extreme',31,31); sc=advanced_scenario('hybrid_labyrinth',73000)
    expert=d['runs'][0]; reactive=d['runs'][1]
    for f in expert['frames'][::37]:
        if f[3] is not None: np.testing.assert_array_equal(f[3:15],normalized(sc.world,RobotState(*f[:3])))
    assert any(-1 in f[3:15] for f in reactive['frames'][:-1]); assert all(-1 not in f[3:15] for f in expert['frames'])

def test_research_data_and_figures():
    d=client.get('/api/research').json(); assert [d[k]['episodes'] for k in ('standard','advanced','crossed')]==[1080,3600,2160]
    assert len(d['figures'])==26 and len(d['inventory'])==6
    for suite in ('standard','advanced','crossed'):
        assert sum(r['n'] for r in d[suite]['rows'])==d[suite]['episodes']
        assert all(r['n']==r['success']+r['collisions']+r['timeouts'] for r in d[suite]['rows'])
    row=next(r for r in d['advanced']['rows'] if r['controller']=='clean_mlp' and r['condition']=='extreme'); assert (row['success'],row['n'])==(149,180)
    assert client.get(d['figures'][0]['url']).headers['content-type']=='image/png'

def test_independent_noise_stream_matches_crossed_audit():
    d=client.get('/api/compare',params=dict(kind='hybrid_labyrinth',map_seed=73000,condition='extreme',model_seed=32,stream=202)).json()
    expected=pd.read_csv(ROOT/'reports/model_audit/crossed_episodes.csv'); expected=expected[(expected.map_seed==73000)&(expected.condition=='extreme')&(expected.model_seed==32)&(expected.stream==202)]
    assert d['noise_seed']==73000202 and len(expected)==2
    errors=[]
    for run in d['runs'][2:]:
        row=expected[expected.controller==run['controller']].iloc[0]; out=run['outcome']; assert (out['status'],out['steps'],out['map_id'])==(row.status,row.steps,row.map_id)
        errors.extend(compare_continuous(out, row, run['controller']))
    assert not errors, '\n'.join(errors)


def test_cross_platform_reported_distance_resolution():
    reference = dict(traveled=22.1895, elapsed_seconds=38.4, min_clearance=0.0439844, goal_distance=0.2214623)
    # Exact Windows discrepancy: one reported distance quantum.
    assert not compare_continuous(dict(reference, traveled=22.1896), reference, 'robust_mlp')
    assert not compare_continuous(dict(reference, traveled=22.1894), reference, 'robust_mlp')
    # Larger changes or nonfinite values must still fail, and the wider
    # distance tolerance must not leak into clearance, goal or timing checks.
    for key, value in [('traveled', 22.1897), ('traveled', float('nan')),
                       ('min_clearance', reference['min_clearance'] + 2e-6),
                       ('goal_distance', reference['goal_distance'] + 2e-6),
                       ('elapsed_seconds', 38.400001)]:
        errors = compare_continuous(dict(reference, **{key: value}), reference, 'robust_mlp')
        assert len(errors) == 1 and errors[0].startswith(f'robust_mlp.{key}:')
