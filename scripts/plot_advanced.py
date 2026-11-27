"""Generate figures and map-clustered paired estimates from measured episodes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from robustnav.advanced import ADVANCED_KINDS,complexity
from robustnav.scenarios import Scenario
from robustnav.world import World
from robustnav.geometry import Rect
from robustnav.noise import STRESS_CONDITIONS
from robustnav.experiment import CONTROLLERS
OUT=Path('reports/advanced'); F=OUT/'figures'; F.mkdir(parents=True,exist_ok=True)
NAMES=dict(zip(CONTROLLERS,['A* Expert','Reactive','Clean MLP','Noise-Augmented MLP']))
COLORS=dict(zip(CONTROLLERS,['#477aa5','#8275a8','#ce9951','#248c83']))

def read_scenario(m):
    d=m['scenario']; w=dict(d['world']); w['obstacles']=tuple(Rect(**r) for r in w['obstacles']); w['start']=tuple(w['start']); w['goal']=tuple(w['goal']); return Scenario(d['seed'],World(**w),tuple(tuple(p) for p in d['path']),d['attempts'])

def draw(ax,sc):
    w=sc.world; ax.set(xlim=(0,w.width),ylim=(0,w.height),aspect='equal',xticks=[],yticks=[])
    for r in w.obstacles: ax.add_patch(Rectangle((r.x,r.y),r.w,r.h,color='#52667b'))
    p=np.array(sc.path); ax.plot(*p.T,'--',color='#748caa',lw=1); ax.scatter(*w.start,s=14,c='#467bb5',zorder=4); ax.scatter(*w.goal,s=22,c='#269b79',marker='*',zorder=4)

def save(fig,name):
    fig.savefig(F/name,dpi=160,bbox_inches='tight',facecolor='white'); plt.close(fig)

def main():
    ms=json.loads((OUT/'test_v1_manifest.json').read_text()); df=pd.read_csv(OUT/'test_v1.csv'); orig=pd.read_csv('reports/test.csv')
    mm=pd.DataFrame([{'map_id':m['map_id'],'kind':m['scenario']['world']['name'],**m['complexity']} for m in ms]); mm.to_csv(OUT/'map_complexity.csv',index=False)
    original_maps=[m for m in json.loads(Path('data/manifest.json').read_text()) if m['split']=='test']; om=pd.DataFrame([{'kind':m['scenario']['world']['name'],**complexity(read_scenario(m))} for m in original_maps]); om.to_csv(OUT/'original_map_complexity.csv',index=False)
    fig,axs=plt.subplots(4,3,figsize=(12,9),layout='constrained')
    for i,k in enumerate(ADVANCED_KINDS):
        for ax,m in zip(axs[i],[m for m in ms if m['scenario']['world']['name']==k][:3]):
            sc=read_scenario(m); draw(ax,sc); ax.set_title(f"{k.replace('_',' ').title()} · {sc.seed}\nTortuosity {m['complexity']['tortuosity']:.2f}×",fontsize=9)
    fig.suptitle('Advanced map gallery — fixed seed examples',fontsize=15); save(fig,'01_advanced_gallery.png')
    df['success']=df.status.eq('success'); df['collision']=df.status.eq('collision'); df['timeout']=df.status.eq('timeout')
    d=df.groupby(['controller','condition']).agg(episodes=('status','size'),success=('success','mean'),collision=('collision','mean'),timeout=('timeout','mean'),mean_episode_time=('elapsed_seconds','mean'),mean_clearance=('min_clearance','mean')).reset_index()
    success_time=df[df.success].groupby(['controller','condition']).elapsed_seconds.mean().rename('successful_time'); d=d.merge(success_time,on=['controller','condition'],how='left'); d.to_csv(OUT/'summary.csv',index=False)
    fam=df.groupby(['kind','controller','condition']).agg(episodes=('status','size'),success=('success','mean'),collision=('collision','mean'),timeout=('timeout','mean'),mean_episode_time=('elapsed_seconds','mean')).reset_index(); fam.to_csv(OUT/'family_summary.csv',index=False)
    for metric,title,ylabel,filename in [('success','Goal success across sensor conditions','Success (%)','02_success.png'),('collision','Collision rate across sensor conditions','Collision (%)','03_collisions.png'),('successful_time','Travel time among successful episodes','Simulated seconds','04_travel_time.png'),('timeout','Timeout rate across sensor conditions','Timeout (%)','05_timeouts.png')]:
        fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
        for c in CONTROLLERS:
            sub=d[d.controller==c].set_index('condition').reindex(STRESS_CONDITIONS); vals=sub[metric]*(100 if metric in ('success','collision','timeout') else 1); ax.plot(list(STRESS_CONDITIONS),vals,'o-',label=NAMES[c],color=COLORS[c])
        ax.set(title=title,ylabel=ylabel); ax.grid(alpha=.2); ax.legend(ncol=2,fontsize=9); save(fig,filename)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,metric,title in zip(axs,['tortuosity','min_route_clearance'],['Route tortuosity (×)','Minimum route clearance (m)']):
        labels=['Original']+[k.replace('_',' ').title() for k in ADVANCED_KINDS]; vals=[om[metric]]+[mm[mm.kind==k][metric] for k in ADVANCED_KINDS]; ax.boxplot(vals,tick_labels=labels); ax.tick_params(axis='x',rotation=30,labelsize=8); ax.set_title(title); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Geometric complexity: original vs advanced maps'); save(fig,'06_complexity.png')
    traces=json.loads((OUT/'test_v1_traces.json').read_text()); fig,axs=plt.subplots(4,4,figsize=(14,10),layout='constrained')
    for i,k in enumerate(ADVANCED_KINDS):
        for j,c in enumerate(CONTROLLERS):
            rec=next(t for t in traces if t['outcome']['kind']==k and t['outcome']['controller']==c); r=rec['outcome']; sc=read_scenario(next(m for m in ms if m['map_id']==r['map_id'])); ax=axs[i,j]; draw(ax,sc); p=np.array(rec['trace']['trail']); ax.plot(*p.T,color=COLORS[c],lw=1.5); ax.set_title(f"{NAMES[c]} · {r['status']}\n{k.replace('_',' ').title()} / {r['elapsed_seconds']:.1f}s",fontsize=8)
    fig.suptitle('Strong-noise trajectories · seed 31 · fixed first map per family'); save(fig,'07_trajectories.png')
    # Paired map-cluster bootstrap, stratified by family, fixed fitted model seeds.
    paired=[]; rng=np.random.default_rng(31)
    for cond in STRESS_CONDITIONS:
        z=df[(df.condition==cond)&df.controller.isin(['clean_mlp','robust_mlp'])].pivot(index=['kind','map_id','seed'],columns='controller',values=['success','elapsed_seconds']); z.columns=['_'.join(c) for c in z.columns]; z['success_delta']=z.success_robust_mlp.astype(float)-z.success_clean_mlp.astype(float); z['both_success']=z.success_robust_mlp.astype(bool)&z.success_clean_mlp.astype(bool); z['time_delta']=np.where(z.both_success,z.elapsed_seconds_clean_mlp-z.elapsed_seconds_robust_mlp,np.nan)
        for metric in ('success_delta','time_delta'):
            # Preserve per-map sums and denominators, including maps with no jointly successful runs.
            grouped=z.groupby(['kind','map_id'])[metric].agg(['sum','count']); draws=[]; nums=[]; dens=[]
            for k in ADVANCED_KINDS:
                a=grouped.loc[k].to_numpy(dtype=float); idx=rng.integers(len(a),size=(4000,len(a))); nums.append(a[idx,0].sum(axis=1)); dens.append(a[idx,1].sum(axis=1))
            den=np.sum(dens,axis=0); boot=np.sum(nums,axis=0)[den>0]/den[den>0]; observed=z[metric].dropna()
            if len(observed): paired.append({'condition':cond,'metric':metric,'estimate':float(observed.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'paired_episodes':len(observed)})
    (OUT/'paired_intervals.json').write_text(json.dumps(paired,indent=2))
    print(d.round(4).to_string(index=False)); print(mm.groupby('kind').mean(numeric_only=True).round(3).to_string()); print('original',om.mean(numeric_only=True).round(3).to_dict())
if __name__=='__main__': main()
