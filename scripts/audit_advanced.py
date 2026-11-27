"""Verify complete advanced benchmark and frozen baseline artifacts."""
import hashlib,json
from pathlib import Path
import pandas as pd
from robustnav.advanced import ADVANCED_KINDS, accepted,tasks,advanced_scenario,complexity,geometry_id
from robustnav.experiment import CONTROLLERS
from robustnav.noise import STRESS_CONDITIONS
OUT=Path('reports/advanced')

def main():
    original=json.loads(Path('reports/advanced/frozen_sha256.json').read_text())
    for p,h in original.items(): assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h, p
    manifest=json.loads(Path('data/manifest.json').read_text()); dev=json.loads(Path('reports/development.json').read_text())
    ids={m['map_id'] for m in manifest+dev}; geoms=set(); counts={}
    for split,n in [('development',40),('test',60)]:
        stem=OUT/f'{split}_v1'; ms=json.loads(stem.with_name(stem.name+'_manifest.json').read_text()); df=pd.read_csv(stem.with_suffix('.csv'))
        assert len(ms)==n and len(df)==n*(8 if split=='development' else 60)
        expected=set(tasks(split)); assert {(m['scenario']['world']['name'],m['scenario']['seed']) for m in ms}==expected
        for m in ms:
            assert m['map_id'] not in ids and m['geometry_id'] not in geoms
            ids.add(m['map_id']); geoms.add(m['geometry_id']); k=m['scenario']['world']['name']; assert accepted(k,m['complexity'])
        assert set(df.map_id)=={m['map_id'] for m in ms}
        assert not df.duplicated(['map_id','controller','condition','seed']).any()
        assert set(df.controller)==set(CONTROLLERS) and set(df.condition)==(set(('clean','strong')) if split=='development' else set(STRESS_CONDITIONS))
        assert (df.groupby(['map_id','seed']).size()==(8 if split=='development' else 20)).all()
        assert (df.groupby(['map_id','seed']).noise_seed.nunique()==1).all()
        assert set(df.status)<={'success','collision','timeout'}
        assert df.efficiency.between(0,1).all() and (df.loc[df.status!='success','efficiency']==0).all()
        assert (df.loc[df.status=='success','goal_distance']<=.230001).all()
        assert (df.loc[df.status=='timeout','steps']==700).all()
        assert (df.loc[df.status=='collision','min_clearance']==0).all()
        assert (df.groupby('map_id').reference_length.nunique()==1).all()
        expert=df[df.controller=='expert']; assert (expert.groupby('map_id').status.nunique()==1).all()
        if split=='development': assert (expert.status=='success').mean()>=.95
        counts[split]={'maps':n,'episodes':len(df),'successes':int((df.status=='success').sum())}
    result={'status':'pass','original_frozen_files':len(original),'advanced_unique_maps':len(geoms),**counts}
    result['sha256']={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('*.csv'))+sorted(OUT.glob('*manifest.json'))}
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
