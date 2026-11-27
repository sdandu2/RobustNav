"""Generate descriptive results and map-cluster bootstrap paired intervals."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from robustnav.experiment import CONTROLLERS
from robustnav.noise import CONDITIONS

def main():
    path=Path('reports/test.csv'); df=pd.read_csv(path)
    df['route_ratio']=df.traveled/df.reference_length; df['success']=df.status.eq('success'); df['collision']=df.status.eq('collision'); df['timeout']=df.status.eq('timeout')
    out=[]
    for (c,n),g in df.groupby(['controller','condition'],sort=False):
        successful=g[g.success]
        out.append(dict(controller=c,condition=n,n=len(g),success_rate=g.success.mean(),collision_rate=g.collision.mean(),timeout_rate=g.timeout.mean(),successful_time_s=successful.elapsed_seconds.mean(),mean_efficiency=g.efficiency.mean(),success_only_efficiency=successful.efficiency.mean(),mean_clearance=g.min_clearance.mean(),successful_route_ratio=successful.route_ratio.mean()))
    pd.DataFrame(out).to_csv('reports/summary.csv',index=False)
    # Paired differences over the same 30 maps, averaging repetitions within maps.
    rng=np.random.default_rng(31); intervals=[]
    for condition in CONDITIONS:
        a=df[(df.condition==condition)&df.controller.isin(['clean_mlp','robust_mlp'])]
        piv=a.pivot(index=['kind','map_id','seed'],columns='controller',values='success').astype(float)
        diff=(piv.robust_mlp-piv.clean_mlp).groupby(level=['kind','map_id']).mean()
        groups=[diff.xs(k).to_numpy() for k in ('open','corridor','cluttered')]
        bootstrap=np.mean(np.stack([rng.choice(g,(10000,len(g)),replace=True).mean(axis=1) for g in groups]),axis=0)
        entry=dict(condition=condition,difference=float(diff.mean()),ci95_low=float(np.quantile(bootstrap,.025)),ci95_high=float(np.quantile(bootstrap,.975)))
        times=a[a.success].pivot(index=['kind','map_id','seed'],columns='controller',values='elapsed_seconds').dropna()
        td=(times.robust_mlp-times.clean_mlp).groupby(level=['kind','map_id']).mean()
        if len(td)==30:
            tg=[td.xs(k).to_numpy() for k in ('open','corridor','cluttered')]
            tb=np.mean(np.stack([rng.choice(g,(10000,len(g)),replace=True).mean(axis=1) for g in tg]),axis=0)
            entry.update(time_difference_s=float(td.mean()),time_ci95_low=float(np.quantile(tb,.025)),time_ci95_high=float(np.quantile(tb,.975)))
        intervals.append(entry)
    Path('reports/paired_intervals.json').write_text(json.dumps(intervals,indent=2))
    print(pd.DataFrame(out).to_string(index=False)); print(intervals)
if __name__=='__main__': main()
