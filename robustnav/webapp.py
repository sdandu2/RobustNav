"""Local browser lab. Playback is a deterministic Python episode, not a JS simulator."""
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import math, json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .advanced import ADVANCED_KINDS, advanced_scenario, complexity
from .scenarios import KINDS, scenario
from .exploratory_maps import EXPLORATORY_KINDS, DESCRIPTIONS
from .experiment import CONTROLLERS, episode, clearance
from .noise import STRESS_CONDITIONS
from .robot import RobotState, Command, propagate
from .sensors import normalized

ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title='RobustNav Laboratory',version='0.7.0')
FAMILIES=KINDS+ADVANCED_KINDS
@lru_cache(maxsize=1)
def catalog():
    standard=json.loads((ROOT/'data/manifest.json').read_text())
    advanced=json.loads((ROOT/'reports/advanced/test_v1_manifest.json').read_text())
    return [dict(kind=m['scenario']['world']['name'],seed=m['scenario']['seed'],map_id=m['map_id'],suite=suite) for suite,rows in [('standard',[m for m in standard if m['split']=='test']),('advanced',advanced)] for m in rows]

@lru_cache(maxsize=6)
def policy(controller,seed):
    return joblib.load(ROOT/'models'/f'{controller}_{seed}.joblib')

@lru_cache(maxsize=12)
def comparison(kind, map_seed, condition, model_seed, stream):
    sc=(advanced_scenario if kind in ADVANCED_KINDS else scenario)(kind,map_seed)
    runs=[]
    noise_seed=map_seed*1000+stream
    for controller in CONTROLLERS:
        model=policy(controller,model_seed) if controller.endswith('mlp') else None
        outcome,_,_,trace=episode(sc,controller,condition,noise_seed,model,trace=True)
        frames=[]; distance=0.; minimum=math.inf; previous=None
        # The episode records pre-action observations. The expert uses clean rays,
        # unlike its recorded corrupted observation; recompute exactly those oracle rays.
        for row in trace['frames']:
            x,y,theta=row[:3]; robot=RobotState(x,y,theta)
            if previous is not None: distance+=math.dist(previous,(x,y))
            previous=(x,y); minimum=min(minimum,clearance(sc.world,robot))
            rays=normalized(sc.world,robot).tolist() if controller=='expert' else row[3:15]
            frames.append([x,y,theta,*rays,*row[-2:],distance,minimum])
        # Add the actual terminal state, without inventing a post-terminal measurement.
        last=frames[-1]; x,y=trace['trail'][-1]; theta=last[2]
        if outcome['status']!='collision':
            state=RobotState(*last[:3]); command=Command(*last[15:17])
            for _ in range(5): state=propagate(state,command,dt=.02)
            theta=state.theta
        frames.append([x,y,theta,*([None]*12),0.,0.,outcome['traveled'],outcome['min_clearance']])
        runs.append(dict(controller=controller,frames=frames,outcome=outcome))
    return dict(kind=kind,map_seed=map_seed,map_id=sc.map_id,condition=condition,model_seed=model_seed,noise_stream=stream,noise_seed=noise_seed,dt=.1,world=asdict(sc.world),path=sc.path,complexity=complexity(sc),runs=runs)

@app.get('/api/catalog')
def get_catalog():
    return dict(maps=catalog(),families=FAMILIES,exploratory_maps=json.loads((ROOT/'data/exploratory_catalog.json').read_text()),exploratory_families=EXPLORATORY_KINDS,environment_descriptions=DESCRIPTIONS,conditions=STRESS_CONDITIONS,model_seeds=[31,32,33],streams=[31,32,33,101,202,303],controllers=CONTROLLERS)

@app.get('/api/compare')
def compare(kind:str='hybrid_labyrinth',map_seed:int=Query(73000,ge=0,le=999999),condition:str='extreme',model_seed:int=31,stream:int=31):
    if kind not in FAMILIES or condition not in STRESS_CONDITIONS or model_seed not in (31,32,33) or stream not in (31,32,33,101,202,303):
        raise HTTPException(422,'Invalid map, condition, model seed or noise stream')
    try: return comparison(kind,map_seed,condition,model_seed,stream)
    except (ValueError,RuntimeError) as e: raise HTTPException(422,str(e)) from e

@lru_cache(maxsize=1)
def research():
    def aggregate(file):
        df=pd.read_csv(ROOT/file); rows=[]
        for (controller,condition),g in df.groupby(['controller','condition']):
            s=g[g.status=='success']; rows.append(dict(controller=controller,condition=condition,n=len(g),success=int(len(s)),collisions=int((g.status=='collision').sum()),timeouts=int((g.status=='timeout').sum()),mean_elapsed=float(g.elapsed_seconds.mean()),mean_success_time=float(s.elapsed_seconds.mean()) if len(s) else None,mean_clearance=float(g.min_clearance.mean())))
        return dict(episodes=len(df),maps=int(df.map_id.nunique()),rows=rows)
    pred=pd.read_csv(ROOT/'reports/model_audit/prediction_metrics.csv'); pred=pred[pred.split=='validation']; metrics=pred.groupby(['controller','condition','output'])[['rmse','mae','r2']].mean().reset_index().to_dict('records')
    inventory=pd.read_csv(ROOT/'reports/model_audit/model_inventory.csv').to_dict('records')
    figures=[]
    for group,folder in [('Standard benchmark','reports/figures'),('Advanced benchmark','reports/advanced/figures'),('Model audit','reports/model_audit/figures')]:
        for p in sorted((ROOT/folder).glob('*.png')): figures.append(dict(group=group,name=p.stem,url='/research-files/'+str(p.relative_to(ROOT/'reports')).replace('\\','/')))
    return dict(standard=aggregate('reports/test.csv'),advanced=aggregate('reports/advanced/test_v1.csv'),crossed=aggregate('reports/model_audit/crossed_episodes.csv'),prediction=metrics,inventory=inventory,figures=figures)

@app.get('/api/research')
def get_research(): return research()

# Only expose curated PNGs, not the filesystem or serialized model files.
@app.get('/research-files/{path:path}')
def figure(path:str):
    allowed={f['url'].removeprefix('/research-files/'):f for f in research()['figures']}
    if path not in allowed: raise HTTPException(404,'Figure not found')
    return FileResponse(ROOT/'reports'/path,media_type='image/png')

from .lab import Settings, Batch, run as lab_run
@app.post('/api/lab/run')
def exploratory(settings: Settings):
    try: return lab_run(settings,policy)
    except (ValueError,RuntimeError) as e: raise HTTPException(422,str(e)) from e

@app.post('/api/lab/batch')
def batch(settings: Batch):
    rows=[]
    try:
        for i in range(settings.maps):
            for j in range(settings.streams):
                for condition in settings.conditions:
                    spec=settings.settings.model_copy(update={'map_seed':settings.settings.map_seed+i,'stream':settings.settings.stream+j,'condition':condition})
                    data=lab_run(spec,policy,trace=False)
                    rows.extend({**r['outcome'],'model_seed':spec.model_seed,'stream':spec.stream} for r in data['runs'])
    except (ValueError,RuntimeError) as e: raise HTTPException(422,str(e)) from e
    return {'exploratory':True,'settings':settings.model_dump(),'rows':rows}

@app.get('/')
def home():
    neon = ROOT/'web/neon/index.html'
    return FileResponse(neon if neon.is_file() else ROOT/'web/index.html')

@app.get('/legacy')
def legacy(): return FileResponse(ROOT/'web/index.html')
app.mount('/static',StaticFiles(directory=ROOT/'web'),name='static')
