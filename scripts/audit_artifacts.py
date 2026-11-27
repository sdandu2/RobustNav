"""Verify data, model, benchmark coverage, pairing and output integrity."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import joblib
from robustnav.scenarios import KINDS,SPLITS
from robustnav.experiment import CONTROLLERS
from robustnav.noise import CONDITIONS

def main():
    manifest=json.load(open('data/manifest.json')); development=json.load(open('reports/development.json'))
    assert len(development)==300 and len({x['map_id'] for x in development})==300
    assert sum(x['status']=='success' for x in development)/300>=.95
    ids={split:{r['map_id'] for r in manifest if r['split']==split} for split in ('train','validation','test')}
    assert list(map(len,ids.values()))==[300,60,30] and len(set.union(*ids.values()))==390
    assert not set.union(*ids.values())&{r['map_id'] for r in development}
    for split in ('train','validation'):
        d=np.load(f'data/{split}.npz'); x,y=d['x'],d['y']; assert x.shape==(len(y),15) and y.shape[1]==2
        assert np.isfinite(x).all() and np.isfinite(y).all() and np.all((x[:,:12]>=0)&(x[:,:12]<=1))
        assert set(d['map_id'])<=ids[split] and np.all((y[:,0]>=0)&(y[:,0]<=.8)&(abs(y[:,1])<=2.400001))
    for c in CONTROLLERS[2:]:
        for seed in (31,32,33):
            p=joblib.load(f'models/{c}_{seed}.joblib'); assert p.mlp.n_features_in_==15 and p.mlp.n_outputs_==2
            assert p.mlp.hidden_layer_sizes==(64,64) and len(p.mlp.loss_curve_)==45
    for split in ('validation','test'):
        path=Path(f'reports/{split}.csv'); df=pd.read_csv(path); expected=720 if split=='validation' else 1080
        assert len(df)==expected and set(df.map_id)==ids[split]
        assert not df.duplicated(['map_id','controller','condition','seed']).any()
        assert set(df.status)<={'success','collision','timeout'}
        assert (df.groupby(['map_id','seed']).size()==12).all()
        assert (df.groupby(['map_id','seed']).noise_seed.nunique()==1).all()
        assert (df.groupby('map_id').reference_length.nunique()==1).all()
        assert df.efficiency.between(0,1).all() and (df.loc[df.status!='success','efficiency']==0).all()
        assert (df.loc[df.status=='success','goal_distance']<=.230001).all()
        assert (df.loc[df.status=='timeout','steps']==700).all()
        assert (df.loc[df.status=='collision','min_clearance']==0).all()
        assert (df[df.controller=='expert'].groupby('map_id').status.nunique()==1).all()
    paths=[Path('data/manifest.json'),Path('data/train.npz'),Path('data/validation.npz'),*sorted(Path('models').glob('*.joblib')),Path('reports/test.csv'),Path('reports/validation.csv')]
    result={'status':'pass','development_maps':300,'training_maps':300,'validation_maps':60,'test_maps':30,'benchmark_episodes':1080,'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    Path('reports/artifact_audit.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
