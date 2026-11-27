import json, collections
from concurrent.futures import ProcessPoolExecutor
from robustnav.scenarios import KINDS,scenario
from robustnav.experiment import episode

def run(arg):
    k,s=arg; sc=scenario(k,s); return episode(sc)[0] | {'attempts':sc.attempts,'waypoints':len(sc.path)}
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as p: rows=list(p.map(run,[(k,1000+i*1000+j) for i,k in enumerate(KINDS) for j in range(100)],chunksize=4))
    print(collections.Counter((r['kind'],r['status']) for r in rows)); print('unique',len({r['map_id'] for r in rows})); print('failures',[(r['kind'],r['map_seed'],r['status']) for r in rows if r['status']!='success']); json.dump(rows,open('reports/development.json','w'),indent=2)
