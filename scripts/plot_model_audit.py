"""Create figures from measured audit CSVs only."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path('reports/model_audit'); FIG=OUT/'figures'; COLORS={'clean_mlp':'#b98239','robust_mlp':'#24877b'}; LABELS={'clean_mlp':'Clean MLP','robust_mlp':'Robust MLP'}; CONDS=['clean','mild','strong','severe','extreme']
def save(fig,name):
    fig.tight_layout(); fig.savefig(FIG/f'{name}.png',dpi=160,bbox_inches='tight'); plt.close(fig)
def main():
    FIG.mkdir(parents=True,exist_ok=True); p=pd.read_csv(OUT/'prediction_metrics.csv'); d=p[p.split=='validation']; fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,out,unit in zip(axs,['linear','angular'],['m/s','rad/s']):
        for c in COLORS:
            a=d[(d.controller==c)&(d.output==out)].groupby('condition').rmse.mean().reindex(CONDS); ax.plot(CONDS,a,'o-',color=COLORS[c],label=LABELS[c]);
        ax.set(title=f'{out.title()} velocity',ylabel=f'RMSE ({unit})'); ax.grid(alpha=.2); ax.legend()
    save(fig,'01_prediction_rmse')
    r=pd.read_csv(OUT/'residuals_seed31.csv'); fig,axs=plt.subplots(2,2,figsize=(9,8))
    for i,out in enumerate(['linear','angular']):
        for j,c in enumerate(COLORS):
            ax=axs[i,j]; a=r[(r.output==out)&(r.condition=='extreme')&(r.controller==c)]; ax.scatter(a.actual,a.predicted,s=3,alpha=.14,c=COLORS[c]); lo=min(a.actual.min(),a.predicted.min()); hi=max(a.actual.max(),a.predicted.max()); ax.plot([lo,hi],[lo,hi],'k--',lw=.8); ax.set(title=f'{LABELS[c]} — {out}',xlabel='Expert action',ylabel='Predicted action')
    save(fig,'02_actual_vs_predicted')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,out in zip(axs,['linear','angular']):
        a=r[(r.output==out)&(r.condition=='extreme')]; lim=abs(a.predicted-a.actual).max(); bins=np.linspace(-lim,lim,70)
        for c in COLORS:
            b=a[a.controller==c]; ax.hist(b.predicted-b.actual,bins=bins,density=True,histtype='step',lw=1.8,color=COLORS[c],label=LABELS[c])
        ax.set(title=f'{out.title()} residuals',xlabel='Predicted − expert',ylabel='Density'); ax.legend()
    save(fig,'03_residual_distribution')
    m=pd.read_csv(OUT/'maneuver_metrics.csv'); fig,axs=plt.subplots(1,2,figsize=(10,4)); names=['straight','moderate_turn','sharp_turn'];
    for ax,out in zip(axs,['linear','angular']):
        for j,c in enumerate(COLORS):
            a=m[(m.controller==c)&(m.output==out)&(m.condition=='extreme')].groupby('maneuver').rmse.mean().reindex(names); ax.bar(np.arange(3)+(j-.5)*.34,a,.34,color=COLORS[c],label=LABELS[c]);
        ax.set(xticks=np.arange(3),xticklabels=['Straight','Moderate','Sharp'],ylabel='RMSE',title=f'{out.title()} velocity'); ax.legend()
    save(fig,'04_maneuver_errors')
    p=pd.read_csv(OUT/'permutation.csv'); fig,axs=plt.subplots(1,2,figsize=(10,4)); names=['rays','waypoint_distance','waypoint_heading','current_speed']
    for ax,out in zip(axs,['linear','angular']):
        for j,c in enumerate(COLORS):
            a=p[(p.controller==c)&(p.output==out)].groupby('group').delta_mse.mean().reindex(names); ax.barh(np.arange(4)+(j-.5)*.34,a,.34,color=COLORS[c],label=LABELS[c]);
        ax.set(yticks=np.arange(4),yticklabels=['Rays','Distance','Heading','Speed'],xlabel='Increase in MSE',title=out.title()); ax.legend()
    save(fig,'05_feature_permutation')
    if (OUT/'learning_curves.csv').exists():
        d=pd.read_csv(OUT/'learning_curves.csv'); fig,axs=plt.subplots(1,2,figsize=(10,4));
        for ax,c in zip(axs,COLORS):
            for split,group in d[d.controller==c].groupby('split'): ax.plot(group.epoch,group.normalized_rmse,'o-',label=split.replace('_',' '));
            ax.set(title=LABELS[c],xlabel='Epoch',ylabel='Normalized action RMSE',yscale='log'); ax.legend(); ax.grid(alpha=.2)
        save(fig,'06_learning_curves')
    if (OUT/'crossed_episodes.csv').exists():
        d=pd.read_csv(OUT/'crossed_episodes.csv'); d['success']=d.status.eq('success'); fig,axs=plt.subplots(2,2,figsize=(9,7));
        for i,cond in enumerate(['severe','extreme']):
            for j,c in enumerate(COLORS):
                ax=axs[i,j]; a=d[(d.controller==c)&(d.condition==cond)].pivot_table(index='model_seed',columns='stream',values='success',aggfunc='mean'); im=ax.imshow(a,vmin=0,vmax=1,cmap='Blues');
                for row in range(3):
                    for col in range(3): ax.text(col,row,f'{a.iloc[row,col]:.0%}',ha='center',va='center',color='white' if a.iloc[row,col]>.65 else 'black')
                ax.set(title=f'{LABELS[c]} — {cond}',xticks=range(3),xticklabels=a.columns,yticks=range(3),yticklabels=a.index,xlabel='Noise stream',ylabel='Model seed')
        save(fig,'07_crossed_seed_success')
    if (OUT/'inference_latency.csv').exists():
        d=pd.read_csv(OUT/'inference_latency.csv'); fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(len(d)); ax.bar(x,d.p95_us,color=[COLORS[c] for c in d.controller],alpha=.65,label='p95'); ax.bar(x,d.median_us,color=[COLORS[c] for c in d.controller],label='Median'); ax.set(xticks=x,xticklabels=[f'{LABELS[c]} {s}' for c,s in zip(d.controller,d.model_seed)],ylabel='Microseconds',title='Warm single-observation inference'); ax.tick_params(axis='x',rotation=20); ax.legend(); save(fig,'08_inference_latency')
if __name__=='__main__': main()
