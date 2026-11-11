"""Plot six quadratic tone prototypes with independent +/-0.5 SD coefficient envelopes.

Usage: python plot_tone_envelopes.py --input tone_results/tone_gaussian_parameters.tsv --outdir tone_results
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

CATEGORIES = ['1','2','3-dipping','3-falling','4','other']
LABELS = {'1':'Tone 1','2':'Tone 2','3-dipping':'Tone 3 - dipping',
          '3-falling':'Tone 3 - falling','4':'Tone 4','other':'Other / neutral'}
COLORS = {'1':'#2878B5','2':'#2C9C74','3-dipping':'#D17D24',
          '3-falling':'#9B61B0','4':'#D04A53','other':'#777E89'}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='/mnt/data/tone_results/tone_gaussian_parameters.tsv')
    parser.add_argument('--outdir', default='/mnt/data/tone_results')
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(args.input, newline='', encoding='utf-8') as f:
        rows = {r['read_tone']: r for r in csv.DictReader(f, delimiter='\t')}

    t = np.linspace(0, 1, 301)
    data = {}
    for category in CATEGORIES:
        row = rows[category]
        mean = np.array([float(row[f'mean_{k}']) for k in 'abc'])
        sd = np.sqrt(np.array([float(row[f'var_{k}']) for k in 'abc']))
        basis = np.stack([np.ones_like(t),t,t*t],axis=1)
        center = basis @ mean
        # Envelope of the entire independent coefficient box +/- 0.5 SD.
        halfwidth = 0.5 * np.abs(basis) @ sd
        data[category] = (center, center-halfwidth, center+halfwidth,mean,sd,int(row['n']))

    fig, axes = plt.subplots(2,3,figsize=(16.8,9.8),sharex=True,sharey=True,layout='constrained')
    for ax, cat in zip(axes.flat, CATEGORIES):
        center, lo, hi, mean, sd, n = data[cat]
        color = COLORS[cat]
        ax.fill_between(t*100,lo,hi,color=color,alpha=0.20,edgecolor='none',label='Independent +/-0.5 SD envelope')
        ax.plot(t*100,center,lw=2.8,color=color,label='Mean fitted curve')
        ax.axhline(0,color='#777777',lw=.75,ls='--',alpha=.55)
        ax.set_title(f'{LABELS[cat]}  (n={n:,})',fontsize=14,fontweight='semibold')
        ax.grid(alpha=.18)
        ax.text(.03,.04,f'a={mean[0]:.2f}, b={mean[1]:.2f}, c={mean[2]:.2f}',transform=ax.transAxes,
                fontsize=9,color='#333333',bbox={'facecolor':'white','alpha':.75,'edgecolor':'none','pad':3})
    for ax in axes[-1,:]:ax.set_xlabel('Normalized syllable time (%)')
    for ax in axes[:,0]:ax.set_ylabel('F0 relative to speaker baseline (semitones)')
    fig.suptitle('Six tonal categories: quadratic mean contours and +/-0.5 SD coefficient envelopes',
                 fontsize=17,fontweight='semibold')
    fig.savefig(outdir/'tone_curves_six_categories.png',dpi=190,bbox_inches='tight')
    fig.savefig(outdir/'tone_curves_six_categories.svg',bbox_inches='tight')
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(13.5,7),layout='constrained')
    for cat in CATEGORIES:
        center,lo,hi,mean,sd,n=data[cat]
        ax.fill_between(t*100,lo,hi,color=COLORS[cat],alpha=.10,edgecolor='none')
        ax.plot(t*100,center,color=COLORS[cat],lw=2.4,label=f'{LABELS[cat]} (n={n:,})')
    ax.axhline(0,color='#888888',lw=.8,ls='--',alpha=.65)
    ax.grid(alpha=.17)
    ax.set_xlabel('Normalized syllable time (%)')
    ax.set_ylabel('F0 relative to speaker baseline (semitones)')
    ax.set_title('Mean tone contours with independent +/-0.5 SD parameter envelopes',fontsize=15)
    ax.legend(ncols=3,loc='upper center',fontsize=10)
    fig.savefig(outdir/'tone_curves_overlay.png',dpi=190,bbox_inches='tight')
    fig.savefig(outdir/'tone_curves_overlay.svg',bbox_inches='tight')
    plt.close(fig)

    with open(outdir/'tone_curve_envelopes.tsv','w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f,delimiter='\t')
        writer.writerow(['read_tone','time_fraction','mean_f0_st','min_f0_st','max_f0_st'])
        for cat in CATEGORIES:
            center,lo,hi,*_=data[cat]
            for ti,mn,l,h in zip(t,center,lo,hi):writer.writerow([cat,f'{ti:.6f}',f'{mn:.8f}',f'{l:.8f}',f'{h:.8f}'])
    print('Saved six-category, overlay, and TSV results:',outdir)

if __name__ == '__main__':main()
