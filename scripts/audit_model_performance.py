"""Check coverage, frozen file integrity and audit artifacts; does not rerun experiments."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from robustnav.advanced import tasks
from scripts.model_audit_crossed import MODELS,SEEDS,STREAMS,CONDITIONS
OUT=Path('reports/model_audit')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    frozen=json.loads((OUT/'frozen_sha256.json').read_text()); assert all(sha(p)==h for p,h in frozen.items())
    d=pd.read_csv(OUT/'crossed_episodes.csv'); assert len(d)==2160; assert not d.duplicated(['map_id','controller','condition','model_seed','stream']).any(); assert set(zip(d.kind,d.map_seed))==set(tasks('test'))
    expected={(c,s,t,n) for c in MODELS for s in SEEDS for t in STREAMS for n in CONDITIONS}; assert all(set(zip(g.controller,g.model_seed,g.stream,g.condition))==expected for _,g in d.groupby('map_id'))
    assert (d.noise_seed==d.map_seed*1000+d.stream).all(); assert set(d.status)<={'success','collision','timeout'}; assert (d.loc[d.status=='timeout','steps']==700).all(); assert (d.loc[d.status=='success','goal_distance']<=.230001).all()
    p=pd.read_csv(OUT/'prediction_metrics.csv'); assert len(p)==264 and set(p.output)=={'linear','angular'} and np.isfinite(p[['rmse','mae','r2']]).all().all(); assert not p.duplicated(['controller','model_seed','split','condition','stream','output']).any()
    v=p[p.split=='validation']; assert (v.n==10290).all(); assert (p[p.split=='train'].n==51860).all()
    r=pd.read_csv(OUT/'learning_replay_check.csv'); assert len(r)==2 and r['match'].all(); assert (r.max_abs_prediction_difference<=1e-5).all()
    l=pd.read_csv(OUT/'learning_curves.csv'); assert len(l)==60
    a=pd.read_csv(OUT/'inference_latency.csv'); assert len(a)==6 and (a.max_batch_single_difference<1e-5).all(); assert (a.p99_us>=a.p95_us).all()
    assert len(list((OUT/'figures').glob('*.png')))==8
    result=dict(status='pass',frozen_files=len(frozen),crossed_episodes=len(d),validation_observations=10290,model_instances=6,learning_replays=2,figures=8,sha256={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='audit.json'})
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
