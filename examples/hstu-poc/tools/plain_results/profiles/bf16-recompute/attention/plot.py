"""Render measured per-case timelines with actual SM IDs, query assignments and K/V key tile IDs."""
from pathlib import Path
import argparse
from statistics import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import ticker
from analyze import rows,groups

PALETTE={'producer_K_acquire':('#a0add0','K slot acquire'),'producer_V_acquire':('#c6cde2','V slot acquire'),
 'producer_K_TMA_issue':('#53658e','K TMA issue'),'producer_V_TMA_issue':('#708ab6','V TMA issue'),
 'consumer_K_wait':('#eca82a','K stage wait'),'consumer_V_wait':('#f5c264','V stage wait'),
 'WG_schedule':('#b69cbd','WG schedule'),'QK_issue':('#17878a','QK issue'),'QK_retire':('#85c9b4','QK retire'),
 'mask_SiLU_cast':('#955397','Scale / mask / SiLU / cast'),'PV_issue':('#285a99','PV issue'),'PV_retire':('#78aad1','PV retire')}
def main(out):
    ma=groups(rows(out/'cta-sm.csv.gz'),['model','H','query_probe'])
    ev=groups(rows(out/'events.csv.gz'),['model','H','query_probe'])
    spans=groups(rows(out/'layer-spans.csv.gz'),['model','H','kind','query_probe','mode'])
    sel=[]
    with PdfPages(out/'attention-timelines.pdf') as pdf:
      for m in 'SM':
        for h in (512,1024,2048):
            bn=128 if m=='S' else 64;query=(h+1024)//128-1;hk=h//bn
            key=m,str(h),str(query)
            options=spans[m,str(h),'detail',str(query),'1'];med=median(float(r['span_us']) for r in options)
            dot=min(options,key=lambda r:abs(float(r['span_us'])-med));pair=(dot['rep'],dot['layer'])
            metadata=[r for r in ma[key] if (r['rep'],r['layer'])==pair]
            e=[r for r in ev[key] if (r['rep'],r['layer'])==pair]
            origin=int(dot['entry_ns'])
            to_us=lambda t:(int(t)-origin)/1000
            target=next(r for r in metadata if r['query']==str(query) and r['head']=='0')
            qid=int(target['cta']);sm=int(target['sm']);owner_color='#377d77';candidate_color='#3772a1'
            fig=plt.figure(figsize=(11.8,8.5));g=fig.add_gridspec(3,1,height_ratios=(1.50,1.05,1.17),hspace=.56,left=.115,right=.974,top=.87,bottom=.17)
            ax,lanes,zoom=[fig.add_subplot(g[i,0]) for i in range(3)]
            fig.text(.045,.966,f'Model {m}   ·   B1   ·   H{h:,}   ·   BF16 full recompute',size=18,weight='bold',color='#173b4b')
            fig.text(.045,.926,f'1,024 candidates · layer {dot["layer"]} · recorded replay {dot["rep"]} · native producer and two math warpgroups per working CTA',size=10)
            for r in metadata:
                active=int(r['query'])>=0
                st=to_us(r['entry_ns']);en=to_us(r['exit_ns']);y=int(r['sm'])
                ax.plot([st,en],[y,y],c='#a1a9ad' if not active else ('#cee3de' if int(r['query'])*128<h else '#cfdeee'),lw=1.0)
                if active:
                    finish=to_us(max(int(r['wg1_math_end_ns']),int(r['wg2_math_end_ns'])))
                    ax.plot([st,finish],[y,y],c=owner_color if int(r['query'])*128<h else candidate_color,lw=1.05)
            ax.set(ylabel='Physical SM ID',ylim=(-4,max(131,max(int(z['sm']) for z in metadata))+4),xlim=(0,float(dot['span_us'])*1.012),yticks=(0,32,64,96,128))
            ax.set_title(f'A   All 132 launched CTAs    ·    {4*(query+1)} assigned output tiles',loc='left',size=11)
            fig.legend(handles=[Patch(color=owner_color,label='History output'),Patch(color=candidate_color,label='Candidate output'),Patch(color='#d6dfe0',label='After math completion'),Patch(color='#a1a9ad',label='No output assigned')],ncol=4,loc='lower right',bbox_to_anchor=(.977,.878),frameon=False,fontsize=7)
            ax.set_xlabel('Time from first CTA entry (µs)',fontsize=9)
            def draw(a,limits=None):
                for z in e:
                    st,en=to_us(z['start_ns']),to_us(z['end_ns'])
                    if limits is not None and (en<limits[0] or st>limits[1]):continue
                    y=2-int(z['wg']);c=PALETTE[z['phase']][0]
                    a.broken_barh([(st,max(.015,en-st))],(y-.27,.54),facecolors=c,linewidth=0)
                a.set(yticks=(2,1,0),yticklabels=('Producer','Math WG 1','Math WG 2'),ylim=(-.5,2.6))
                a.set_xlabel('Time from first CTA entry (µs)',fontsize=9)
                a.grid(axis='y',color='#888',alpha=.13)
                if limits:a.set_xlim(*limits)
            draw(lanes,(0,float(dot['span_us'])*1.012))
            lanes.set_title(f'B   CTA {qid}, SM {sm}, head 0   ·   candidate query rows {query*128:,}–{(query+1)*128-1:,}',loc='left',size=11)
            # Show the native jump from this candidate's diagonal rectangle to the newest history tile.
            work=[z for z in e if z['wg']=='1' and z['phase']=='QK_issue']
            bytile={int(z['tile']):z for z in work}
            tiles=sorted(bytile,reverse=True)[:(4 if m=='M' else 3)]
            segment=[z for z in e if z['wg']!='0' and int(z['tile']) in tiles]
            lo=min(to_us(z['start_ns']) for z in segment)-.3;hi=max(to_us(z['end_ns']) for z in segment)+.5
            draw(zoom,(max(0,lo),hi));zoom.set_ylim(-.5,3.15)
            for z in [bytile[t] for t in tiles]:
                t=int(z['tile']);loc=to_us(z['start_ns'])
                desc=f'C{t-hk}' if t>=hk else f'H{t}'
                zoom.axvline(loc,color='#55656c',ls=':',lw=.55)
                zoom.text(loc,2.58,desc,ha='left',va='bottom',fontsize=8,weight='bold')
            zoom.set_title(f'C   Candidate-to-history transition    ·    key tile labels cover {bn} rows each',loc='left',size=11)
            for a in (ax,lanes,zoom):
                a.spines[['top','right']].set_visible(False);a.xaxis.set_major_locator(ticker.MaxNLocator(9));a.tick_params(labelsize=8)
            fig.legend(handles=[Patch(color=c,label=n) for c,n in PALETTE.values()],loc='lower center',bbox_to_anchor=(.5,.052),ncol=6,frameon=False,fontsize=8)
            fig.text(.045,.032,'TMA marks bound issuing the transfer. Retirement marks include waiting for issued WGMMA work. Durations include timestamp overhead.',fontsize=8,color='#435761')
            name=f'{m}-B1-H{h}-timeline'
            pdf.savefig(fig)
            fig.savefig(out/(name+'.pdf'));fig.savefig(out/(name+'.png'),dpi=155);plt.close(fig)
            sel.append(dict(model=m,H=h,rep=dot['rep'],layer=dot['layer'],cta=qid,sm=sm,query=query,head=0))
    from analyze import save
    save(out/'timeline-selection.csv',sel)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);main(a.parse_args().out)
