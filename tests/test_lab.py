import numpy as np
import pytest
from fastapi.testclient import TestClient
from robustnav.webapp import app,policy
from robustnav.lab import Settings,SensorFault,make_scenario
c=TestClient(app)
def test_preset_parity_and_telemetry():
    standard=c.get('/api/compare').json(); new=c.post('/api/lab/run',json={'condition':'extreme'}).json()
    for a,b in zip(standard['runs'],new['runs']):
        assert a['outcome']==b['outcome']; assert b['telemetry'][-1] is None
        if b['controller'].endswith('mlp'):
            t=b['telemetry'][0]; assert len(t['features'])==15 and list(map(len,t['hidden']))==[64,64]
            np.testing.assert_allclose(policy(b['controller'],31).predict_one(np.array(t['features'],dtype=np.float32)),b['frames'][0][15:17])
@pytest.mark.parametrize('pattern',['independent','persistent','burst','bias','ablation'])
def test_faults_reproducible_and_preserve_state(pattern):
    s=Settings(pattern=pattern,dropout=.35,sigma=.2,bias=.1,disabled=[2]); a,b=SensorFault(s,123),SensorFault(s,123); obs=np.full(15,.5,dtype=np.float32); frames=[]
    for _ in range(30):
        x,y=a.apply(obs),b.apply(obs); np.testing.assert_array_equal(x,y); np.testing.assert_array_equal(x[12:],obs[12:]); assert np.all((x[:12]==-1)|((x[:12]>=0)&(x[:12]<=1))); assert np.all(obs==.5); frames.append(x)
        if pattern!='ablation': assert x[2]==-1
        else: assert np.all(x[:12]==1)
    if pattern=='persistent': assert all(np.array_equal(x[:12]==-1,frames[0][:12]==-1) for x in frames)
def test_custom_all_missing_and_expert_oracle():
    d=c.post('/api/lab/run',json={'kind':'open','map_seed':30000,'dropout':1,'time_limit':10,'controllers':['expert','robust_mlp']}).json()
    assert all(-1 not in f[3:15] for f in d['runs'][0]['frames'][:-1]); assert all(f[3:15]==[-1]*12 for f in d['runs'][1]['frames'][:-1]); assert all(r['outcome']['steps']<=100 for r in d['runs'])
def test_custom_geometry_and_validation():
    m={'start':[1,4],'goal':[11,4],'obstacles':[{'x':5,'y':0,'w':1,'h':3}]}; assert make_scenario(Settings(custom_map=m)).world.name=='custom'
    r=c.post('/api/lab/run',json={'custom_map':m,'controllers':['expert'],'condition':'clean','time_limit':30}); assert r.status_code==200 and r.json()['runs'][0]['outcome']['status']=='success'
    m['obstacles'][0]['h']=8; assert c.post('/api/lab/run',json={'custom_map':m,'controllers':['expert']}).status_code==422
def test_batch_and_bounds():
    base={'kind':'open','map_seed':30000,'controllers':['expert'],'time_limit':10}; r=c.post('/api/lab/batch',json={'settings':base,'maps':2,'streams':2,'conditions':['clean','custom']}); assert r.status_code==200; assert len(r.json()['rows'])==8
    assert c.post('/api/lab/batch',json={'settings':{},'maps':5,'streams':3,'conditions':['clean','strong']}).status_code==422
    for d in ({'sigma':1},{'disabled':[12]},{'controllers':[]},{'dropout':-1},{'time_limit':181}): assert c.post('/api/lab/run',json=d).status_code==422
