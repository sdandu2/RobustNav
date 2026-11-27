"""Generate research figures from verified experiment artifacts."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from robustnav.scenarios import scenario,KINDS
from robustnav.experiment import CONTROLLERS,episode
from robustnav.noise import CONDITIONS
from scripts.run_benchmark import get_model

F=Path('reports/figures'); F.mkdir(parents=True,exist_ok=True)
LABELS=['A* Expert','Reactive','Clean MLP','Noise-Augmented MLP']; COLORS=['#4975a9','#9a86b3','#d39b50','#269482']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
def save(fig,name):
    fig.tight_layout(); fig.savefig(F/f'{name}.png',bbox_inches='tight'); plt.close(fig)
def mapplot(ax,sc):
    ax.set(xlim=(0,12),ylim=(0,8),aspect='equal'); ax.set_xticks([]); ax.set_yticks([])
    for r in sc.world.obstacles: ax.add_patch(Rectangle((r.x,r.y),r.w,r.h,color='#8b9aab'))
    path=np.asarray(sc.path); ax.plot(*path.T,'--',color='#788391',lw=1,label='A* route'); ax.scatter(*sc.world.start,marker='o',s=20,color='#4975a9'); ax.scatter(*sc.world.goal,marker='*',s=60,color='#269482')
def main():
    fig,axs=plt.subplots(2,3,figsize=(10,5))
    for i,k in enumerate(KINDS):
        for j in range(2):
            sc=scenario(k,1000+i*1000+j); mapplot(axs[j,i],sc); axs[j,i].set_title(f'{k.title()} · {sc.seed}')
    fig.suptitle('Randomized Environment Examples'); save(fig,'01_environment_gallery')
    tr=json.load(open('reports/training.json')); fig,ax=plt.subplots(figsize=(7,4))
    for c,color in zip(CONTROLLERS[2:],COLORS[2:]):
        curves=np.array([r['loss_curve'] for r in tr if r['controller']==c]); ax.plot(np.arange(1,curves.shape[1]+1),curves.mean(axis=0),label=LABELS[CONTROLLERS.index(c)],color=color); ax.fill_between(np.arange(1,curves.shape[1]+1),curves.min(axis=0),curves.max(axis=0),alpha=.16,color=color)
    ax.set(title='Behavior Cloning Training Loss',xlabel='Epoch',ylabel='Normalized MLP loss',yscale='log'); ax.legend(); save(fig,'02_training_loss')
    df=pd.read_csv('reports/test.csv'); df['success']=df.status.eq('success'); df['collision']=df.status.eq('collision')
    for metric,title,filename in [('success','Goal Success Rate','03_success'),('collision','Collision Rate','04_collision'),('efficiency','Success-Weighted Path Efficiency','07_path_efficiency_capped')]:
        fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(3)
        for i,c in enumerate(CONTROLLERS):
            vals=df[df.controller==c].groupby('condition')[metric].mean().reindex(CONDITIONS); ax.bar(x+(i-1.5)*.19,vals*100,.18,label=LABELS[i],color=COLORS[i])
        ax.set(title=title,xlabel='Sensor condition',ylabel='Percent',ylim=(0,105),xticks=x,xticklabels=[n.title() for n in CONDITIONS]); ax.legend(fontsize=8,ncol=2); save(fig,filename)
    fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(3)
    for i,c in enumerate(CONTROLLERS):
        sub=df[(df.controller==c)&df.success].copy(); sub['ratio']=sub.traveled/sub.reference_length
        vals=sub.groupby('condition').ratio.mean().reindex(CONDITIONS); ax.bar(x+(i-1.5)*.19,vals,.18,label=LABELS[i],color=COLORS[i])
    ax.axhline(1,color='#697786',ls='--',lw=1); ax.set(title='Distance Traveled / A* Route Length (Successes)',ylabel='Length ratio',xticks=x,xticklabels=[n.title() for n in CONDITIONS]); ax.legend(fontsize=8,ncol=2); save(fig,'07_path_efficiency')
    fig,ax=plt.subplots(figsize=(7,4))
    for i,c in enumerate(CONTROLLERS):
        vals=df[df.controller==c].groupby('condition').success.mean().reindex(CONDITIONS); ax.plot(list(CONDITIONS),vals*100,marker='o',label=LABELS[i],color=COLORS[i])
    ax.set(title='Navigation Robustness Across Noise Conditions',ylabel='Success (%)',ylim=(0,105)); ax.legend(fontsize=8); save(fig,'05_robustness')
    fig,axs=plt.subplots(1,3,figsize=(11,3.6),sharey=True)
    for ax,cond in zip(axs,CONDITIONS):
        a=df[df.condition==cond].pivot_table(index='controller',columns='kind',values='success').reindex(index=CONTROLLERS,columns=KINDS).to_numpy()*100
        im=ax.imshow(a,vmin=0,vmax=100,cmap='Blues',aspect='auto'); ax.set(title=cond.title(),xticks=range(3),xticklabels=[k.title() for k in KINDS],yticks=range(4),yticklabels=LABELS)
        for i in range(4):
            for j in range(3): ax.text(j,i,f'{a[i,j]:.0f}%',ha='center',va='center',color='white' if a[i,j]>65 else 'black')
    fig.suptitle('Goal Success by Environment and Noise'); save(fig,'06_environment_heatmap')
    fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(3)
    for i,c in enumerate(CONTROLLERS):
        vals=df[(df.controller==c)&df.success].groupby('condition').elapsed_seconds.mean().reindex(CONDITIONS); ax.bar(x+(i-1.5)*.19,vals,.18,label=LABELS[i],color=COLORS[i])
    ax.set(title='Mean Travel Time (Successful Episodes Only)',ylabel='Seconds',xticks=x,xticklabels=[n.title() for n in CONDITIONS]); ax.legend(fontsize=8,ncol=2); save(fig,'08_travel_time')
    # Fixed first test map of each category, not a best-case selection.
    fig,axs=plt.subplots(3,4,figsize=(13,7)); trace_dir=Path('reports/trajectories'); trace_dir.mkdir(exist_ok=True)
    for i,k in enumerate(KINDS):
        sc=scenario(k,30000+i*1000)
        for j,c in enumerate(CONTROLLERS):
            row,_,_,trace=episode(sc,c,'strong',sc.seed*1000+31,get_model(c,31),trace=True); ax=axs[i,j]; mapplot(ax,sc); trail=np.asarray(trace['trail']); ax.plot(*trail.T,color=COLORS[j],lw=1.4); ax.set_title(f'{k.title()} · {row["status"].title()}',fontsize=9)
            (trace_dir/f'{k}_{c}.json').write_text(json.dumps({'outcome':row,'trace':trace}))
            if i==0: ax.set_title(f'{LABELS[j]}\n{row["status"].title()}',fontsize=9)
    fig.suptitle('Fixed Held-Out Trajectories · Strong Noise · Seed 31'); save(fig,'09_trajectories')
    if Path('reports/validation_ablation.csv').exists():
        ab=pd.read_csv('reports/validation_ablation.csv'); val=pd.read_csv('reports/validation.csv'); fig,ax=plt.subplots(figsize=(7,4));
        for i,c in enumerate(CONTROLLERS[2:]):
            a=val[(val.controller==c)&(val.condition=='clean')&(val.status=='success')].elapsed_seconds.mean(); b=ab[(ab.controller==c)&(ab.status=='success')].elapsed_seconds.mean(); ax.bar(np.arange(2)+(i-.5)*.35,[a,b],.33,color=COLORS[i+2],label=LABELS[i+2])
        ax.set(title='Sensor Ablation (Validation Maps)',ylabel='Mean successful travel time (s)',xticks=[0,1],xticklabels=['Real clean rays','Constant rays']); ax.legend(); save(fig,'10_sensor_ablation')
if __name__=='__main__': main()
