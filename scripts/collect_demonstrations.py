"""Collect map-grouped demonstrations, retaining metadata on all attempts."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import asdict
import json
import numpy as np
from robustnav.scenarios import KINDS,SPLITS,scenario
from robustnav.experiment import episode

def collect(task):
    split,k,s=task; sc=scenario(k,s)
    row,x,y,_=episode(sc,collect=split!='test') if split!='test' else (None,None,None,None)
    return split,sc,row,x,y

def main():
    out=Path('data'); out.mkdir(exist_ok=True)
    tasks=[(split,k,base+i*1000+j) for split in ('train','validation','test') for base,n in [SPLITS[split]] for i,k in enumerate(KINDS) for j in range(n)]
    with ProcessPoolExecutor(max_workers=4) as p: results=list(p.map(collect,tasks,chunksize=3))
    manifest=[]
    for split,sc,row,x,y in results:
        manifest.append({'split':split,'map_id':sc.map_id,'seed':sc.seed,'scenario':asdict(sc),'expert':row})
    assert len({r['map_id'] for r in manifest})==len(manifest)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    for split in ('train','validation'):
        entries=[(sc,row,x,y) for sp,sc,row,x,y in results if sp==split]
        # Retain all attempted episodes in manifest; only successful expert trajectories train.
        good=[(sc,x,y) for sc,row,x,y in entries if row['status']=='success']
        x=np.concatenate([x for sc,x,y in good]); y=np.concatenate([y for sc,x,y in good]); ids=np.concatenate([np.repeat(sc.map_id,len(x)) for sc,x,y in good])
        assert x.shape==(len(y),15) and y.shape[1]==2 and np.isfinite(x).all() and np.isfinite(y).all()
        assert ((y[:,0]>=0)&(y[:,0]<=.8)&(abs(y[:,1])<=2.400001)).all()
        np.savez_compressed(out/f'{split}.npz',x=x,y=y,map_id=ids)
        print(split,len(good),'/',len(entries),'maps',len(x),'rows',flush=True)
if __name__=='__main__': main()
