"""Show the observer sensitivity without attributing whole-kernel time to overlapping lanes."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def main(out):
    phase=rows(out/'sparse-phase-comparison.csv')
    calibration=rows(out/'sparse-probe-calibration.csv')
    colors=['#ba7b0c','#6255a0','#156a77']
    fig,axes=plt.subplots(2,2,figsize=(11.6,6.8),layout='constrained',gridspec_kw={'height_ratios':[1,1.5]})
    fig.suptitle('Observer sensitivity    ·    B1, 1,024 candidates',fontsize=16,weight='bold',ha='left',x=.07)
    for col,m in enumerate('SM'):
        opts=[r for r in calibration if r['model']==m];order=sorted(opts,key=lambda r:int(r['H']))
        ax=axes[0,col]
        for field,style,colr,txt in [('untouched_kernel_nsight_us','-','#263944','Released kernel (Nsight)'),('sparse_median_envelope_us','--','#008b81','One phase, one CTA'),('detailed_median_envelope_us',':','#b45e25','Detailed cluster trace')]:
            ax.plot(range(3),[float(r[field]) for r in order],linestyle=style,c=colr,marker='o',ms=4,lw=1.6,label=txt)
        ax.set(title=f'Model {m} fused attention',ylabel='Median kernel span (µs)')
        if col==0:ax.legend(loc='upper left',frameon=False,fontsize=8)
        ax=axes[1,col]
        for mode in (1,2,3):
            p=sorted((r for r in phase if r['model']==m and int(r['mode'])==mode),key=lambda r:int(r['H']))
            x=np.arange(3)+(mode-2)*.17
            a=[float(r['sparse_total_us']) for r in p];b=[float(r['detail_total_us']) for r in p]
            colr=colors[mode-1]
            ax.vlines(x,a,b,linewidth=1.5,colors=colr,alpha=.7)
            ax.scatter(x,a,s=23,c=colr)
            ax.scatter(x,b,s=32,edgecolor=colr,facecolor='white',linewidth=1.4)
        ax.set(title=f'Model {m} longest-work output tile',ylabel='Mean sampled time per math WG (µs)',xlabel='History rows')
        for a in (axes[0,col],axes[1,col]):
            a.set(xticks=range(3),xticklabels=['512','1,024','2,048'],xlim=(-.34,2.34));a.spines[['top','right']].set_visible(False)
            a.set_axisbelow(True);a.grid(axis='y',linewidth=.5,color='#d9e2e5')
    handles=[Line2D([],[],color=c,lw=3,label=l) for c,l in zip(colors,['K/V stage wait','Scale/mask/SiLU/cast','QK/PV issue and retirement'])]
    handles.extend([Line2D([],[],marker='o',c='#32434b',linestyle='none',label='Sparse'),Line2D([],[],marker='o',c='#32434b',markerfacecolor='white',linestyle='none',label='Detailed')])
    fig.legend(handles=handles,loc='outside lower center',ncol=5,fontsize=9,frameon=False)
    for suffix in ('png','pdf'):fig.savefig(out/f'phase-probe-sensitivity.{suffix}',dpi=170)
    plt.close(fig)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('out',type=Path);main(ap.parse_args().out)
