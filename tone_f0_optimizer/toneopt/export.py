"""Tabular results and clear before/after visual diagnostics."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .model import PAIRS, basis_matrix, curves, endpoint_values
from .data import DataModel

COLORS={'1':'#2979B5','2':'#25966D','3':'#C68128','4':'#C85054'}


def table(path:Path,header,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(header);w.writerows(rows)


def json_safe(o):
    if isinstance(o,np.ndarray):return o.tolist()
    if isinstance(o,np.generic):return o.item()
    if isinstance(o,Path):return str(o)
    raise TypeError(type(o).__name__)


def write_method(path:Path,method:str,grid,k,model:DataModel,obj,cfg:dict,history:list):
    path.mkdir(parents=True,exist_ok=True)
    theta=grid.decode(k)
    score=obj.scores(theta)
    time=np.linspace(0,1,int(cfg['outputs']['plot_time_points']))
    reference=curves(model.means,time)
    optimized=curves(theta,time)
    coeff=[]
    for i,cat in enumerate(model.tone_ids):
        coeff.append([cat,model.labels[i],int(model.counts[i]),
                      *model.means[i],*model.stds[i],*theta[i],
                      *(theta[i]-model.means[i]),
                      *k.reshape(4,-1)[i],optimized[i,0],optimized[i,-1]])
    table(path/'optimized_coefficients.tsv',
          ['tone','source_category','n', *[f'mean_{x}' for x in 'abcd'[:theta.shape[1]]],
           *[f'sd_{x}' for x in 'abcd'[:theta.shape[1]]], *list('abcd'[:theta.shape[1]]),
           *[f'delta_{x}' for x in 'abcd'[:theta.shape[1]]],
           *[f'grid_k_{x}' for x in 'abcd'[:theta.shape[1]]], 'f0_start_st','f0_end_st'],coeff)
    table(path/'curves.tsv',['tone','time_fraction','reference_f0_st','optimized_f0_st'],
          ([tone,float(t),float(reference[i,j]),float(optimized[i,j])]
           for i,tone in enumerate(model.tone_ids) for j,t in enumerate(time)))
    sample_times=np.linspace(0,1,7)
    sample_st=curves(theta,sample_times)
    sample_cents=100*(sample_st-sample_st[0,0])
    cents_header=['tone','start_cents','t_1_6_cents','t_2_6_cents','t_3_6_cents','t_4_6_cents','t_5_6_cents','end_cents']
    def write_cents(filename, values):
        table(path/filename, cents_header,
              ([f'Tone {tone}', *[float(x) for x in values[i]]]
               for i,tone in enumerate(model.tone_ids)))
    write_cents('optimized_tones_cents.tsv',sample_cents)
    start_range=float(np.ptp(sample_cents[:,0]))
    if start_range <= 1e-12:
        raise ValueError('Cannot scale tone starts to 90 cents: all start values coincide')
    normalized=sample_cents*(90.0/start_range)
    write_cents('optimized_tones_cents_start_range_90.tsv',normalized)
    for percent in range(95, 9, -5):
        write_cents(f'optimized_tones_cents_start_range_90_scale_{percent:03d}.tsv',normalized*(percent/100))
    pair_rows=[];diff_rows=[]
    for p,(i,j) in enumerate(PAIRS):
        d=optimized[i]-optimized[j]
        for ti,di in zip(time,d):
            diff_rows.append([model.tone_ids[i],model.tone_ids[j],float(ti),float(di),
                              float(max(abs(di)-obj.threshold,0))])
        pair_rows.append([model.tone_ids[i],model.tone_ids[j],float(score['distances'][p]),
                          float(score['hinge_by_pair'][p]),float(score['time_over_by_pair'][p]),
                          float(np.max(np.abs(d)))])
    table(path/'pairwise_metrics.tsv',
          ['tone_i','tone_j','rms_separation_st','integrated_hinge_st','time_above_threshold_fraction','max_absolute_f0_difference_st'],pair_rows)
    table(path/'pairwise_difference_curves.tsv',
          ['tone_i','tone_j','time_fraction','difference_st','hinge_excess_st'],diff_rows)
    table(path/'optimization_history.tsv',['iteration','restart','score','kind'],
          ([h[k] for k in ('iteration','restart','score','kind')] for h in history))
    summary={k:float(score[k]) for k in ('score','separation','worst_rms','mean_rms','hinge','naturalness','mean_time_above')}
    summary.update(method=method,numerical_constraints=endpoint_values(theta).tolist(),
                   constraint_minimum_gap=grid.gap,coefficient_step=grid.step,
                   source_categories=list(model.labels),optimized_coefficients=theta.tolist())
    (path/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if cfg['outputs'].get('render_plots',True):
        dpi=int(cfg['outputs']['plot_dpi'])
        _plots(path,model,theta,reference,optimized,time,obj.threshold,dpi,grid)
    return summary


def _plots(path,model,theta,reference,optimized,time,threshold,dpi,grid):
    fig,ax=plt.subplots(figsize=(9,6),layout='constrained')
    for i,tone in enumerate(model.tone_ids):
        ax.plot(time*100,optimized[i],color=COLORS[tone],lw=2.5,label=f'Tone {tone} ({model.labels[i]})')
    ax.set_title('Optimized tone contours')
    ax.set_xlabel('Normalized syllable time (%)')
    ax.set_ylabel('F0 relative to speaker median (ST)')
    ax.grid(alpha=.2)
    ax.legend()
    fig.savefig(path/'optimized_tones_together.png',dpi=dpi,bbox_inches='tight')
    plt.close(fig)

    fig,axs=plt.subplots(2,2,figsize=(12.8,8.1),sharex=True,layout='constrained')
    basis=basis_matrix(time,theta.shape[1])
    for i,ax in enumerate(axs.flat):
        mean=model.means[i]
        sd=model.stds[i]
        # Shading is the independent coefficient box, as in the earlier plots.
        halfwidth=np.abs(basis)@(sd*0.5)
        color=COLORS[model.tone_ids[i]]
        ax.fill_between(time*100,reference[i]-halfwidth,reference[i]+halfwidth,
                        color=color,alpha=.12,label='Natural mean +/-0.5 SD (coefficient box)')
        ax.plot(time*100,reference[i],ls='--',lw=1.8,color=color,alpha=.65,label='Natural mean')
        ax.plot(time*100,optimized[i],lw=2.6,color=color,label='Optimized')
        ax.axhline(0,ls=':',color='#666',lw=.8)
        ax.set_title(f'Tone {model.tone_ids[i]}  |  {model.labels[i]}',fontweight='semibold')
        ax.grid(alpha=.2)
        if i>=2:ax.set_xlabel('Normalized syllable time (%)')
        if i%2==0:ax.set_ylabel('F0 relative to speaker median (ST)')
        ax.legend(fontsize=8,loc='best')
    fig.suptitle('Optimized quadratic tonal contours vs natural reference',fontsize=15)
    fig.savefig(path/'optimized_tone_contours.png',dpi=dpi,bbox_inches='tight');plt.close(fig)

    fig,axs=plt.subplots(2,3,figsize=(15.2,7.7),sharex=True,layout='constrained')
    for ax,(i,j) in zip(axs.flat,PAIRS):
        diff=optimized[i]-optimized[j]
        ax.fill_between(time*100,threshold,np.maximum(diff,threshold),
                        where=diff>threshold,color='#E4A061',alpha=.35)
        ax.fill_between(time*100,-threshold,np.minimum(diff,-threshold),
                        where=diff<-threshold,color='#E4A061',alpha=.35)
        ax.plot(time*100,diff,color='#344C73',lw=2.2)
        ax.axhline(threshold,ls='--',lw=1.0,color='#BC5636')
        ax.axhline(-threshold,ls='--',lw=1.0,color='#BC5636')
        ax.axhline(0,lw=.7,color='#777')
        ax.grid(alpha=.18)
        ax.set_title(f'Tone {model.tone_ids[i]} minus Tone {model.tone_ids[j]}')
        ax.set_xlabel('Time (%)')
        if (i,j) in [PAIRS[0],PAIRS[3]]:ax.set_ylabel('F0 difference (ST)')
    fig.suptitle(f'Six pairwise differences and hinge violations beyond +/-{threshold:g} semitones',fontsize=14)
    fig.savefig(path/'pairwise_hinge_curves.png',dpi=dpi,bbox_inches='tight');plt.close(fig)


def write_comparison(path:Path,model,original,solutions:dict,threshold,dpi):
    path.mkdir(parents=True,exist_ok=True)
    t=np.linspace(0,1,301)
    fig,axs=plt.subplots(2,2,figsize=(12.5,8),sharex=True,layout='constrained')
    for i,ax in enumerate(axs.flat):
        ax.plot(t*100,curves(model.means,t)[i],color='#6A7781',lw=1.8,ls='--',label='Original mean')
        for name,theta in solutions.items():
            col={'global':'#007DAA','adam':'#D17530'}.get(name,'black')
            ax.plot(t*100,curves(theta,t)[i],color=col,lw=2.5,label=name.capitalize())
        ax.set_title(f'Tone {model.tone_ids[i]}  |  {model.labels[i]}')
        ax.axhline(0,color='#999',lw=.75,ls=':')
        ax.grid(alpha=.17)
        if i>=2:ax.set_xlabel('Time (%)')
        if i%2==0:ax.set_ylabel('F0 (speaker-relative ST)')
        ax.legend(loc='best',fontsize=9)
    fig.suptitle('Global vs. Adam: quadratic tone prototypes',fontsize=16)
    fig.savefig(path/'optimizer_comparison.png',dpi=dpi,bbox_inches='tight')
    plt.close(fig)
    import csv
    fields=['method','score','separation','worst_rms','mean_rms','hinge','naturalness','mean_time_above']
    with (path/'optimizer_comparison.tsv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(fields)
        for method,metrics in original.items():
            w.writerow([method,*[metrics[key] for key in fields[1:]]])
