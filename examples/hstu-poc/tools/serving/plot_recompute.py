"""Render aligned full-recompute throughput and measured device-busy curves."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FuncFormatter,NullLocator
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from analyze_dense import ORIGINAL

SERIES=[(1024,'#2671a5','o','circle'),(2048,'#c54135','P','cross'),(4096,'#bc6810','s','square'),
        (8192,'#208066','^','triangle-up'),(16384,'#af477a','D','diamond'),(32768,'#6254a0','v','triangle-down')]
MODELS=('S','M','L')
INK='#233744'

def plots(out):
    with (out/'capacity_by_target.csv').open() as fp: rows=list(csv.DictReader(fp))
    groups={(m,l):[r for r in rows if r['status']=='supported' and r['model']==m and int(r['tokens'])==l]
            for m in MODELS for l,*_ in SERIES}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#90a3a9',
                         'xtick.color':'#42535d','ytick.color':'#42535d','pdf.fonttype':42})
    handles=[Line2D([],[],ls='none',marker=s,ms=6.5,color=c,label=f'{l:,}') for l,c,s,_ in SERIES]
    for key,title,ylabel,stem in [
        ('stable_req_s','Full recompute throughput at each p99 latency budget','Largest stable throughput (requests/s per GPU)','serving_capacity_by_p99'),
        ('gpu_busy_pct','GPU utilization at each supported full-recompute point','GPU busy time (% of measured serving window)','gpu_utilization_by_p99')]:
        fig,axes=plt.subplots(3,1,figsize=(12.8,9.4),sharex=True)
        fig.subplots_adjust(left=.114,right=.973,bottom=.113,top=.815,hspace=.40)
        fig.text(.114,.955,title,size=20,weight='bold')
        fig.text(.114,.918,'H100   ·   Full history + 256 candidates   ·   B=1 arrivals, server-side auto-batching   ·   GPU batch depth 2',size=11,color='#4d626b')
        fig.text(.114,.877,'History tokens',size=10,weight='bold')
        fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.222,.897),frameon=False,ncol=6,columnspacing=1.35,handletextpad=.35)
        fig.text(.029,.478,ylabel,rotation=90,ha='center',va='center',size=12)
        fig.text(.54,.041,'p99 latency budget (ms)',ha='center',size=12)
        note=('Each marker is the highest rate jointly supported by a majority of stable, zero-error repeats at that budget.'
              if key=='stable_req_s' else 'Device busy time comes from the same repeats that support the plotted throughput, weighted by measured duration.')
        fig.text(.114,.013,note,size=9,color='#526771')
        for ax,m in zip(axes,MODELS):
            vals=[]
            ax.set_title('Model '+m,loc='left',weight='bold',size=12,pad=5)
            for l,c,s,_ in SERIES:
                rs=[r for r in groups[m,l] if r['plot_point']=='True']
                x=[float(r['p99_target_ms']) for r in rs]
                y=[float(r[key]) for r in rs]
                marks=ax.scatter(x,y,s=25,marker=s,color=c,edgecolor='white',linewidth=.45,zorder=3)
                assert [(float(a),float(b)) for a,b in marks.get_offsets()]==list(zip(x,y))
                vals+=y
            ax.set_xscale('log');ax.set_xlim(.219,2265)
            if key=='stable_req_s':
                ax.set_yscale('log');ax.set_ylim(min(vals)*.72,max(vals)*1.45)
                ax.yaxis.set_major_locator(FixedLocator([v for v in (.1,1,10,100,1000,10000) if ax.get_ylim()[0]<v<ax.get_ylim()[1]]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.0f}' if v>=1 else f'{v:g}'))
            else:
                ax.set_ylim(-4,105);ax.set_yticks([0,25,50,75,100])
            ax.xaxis.set_major_locator(FixedLocator(ORIGINAL))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.0f}' if v>=100 else f'{v:g}'))
            ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
            ax.tick_params(axis='both',labelsize=9,length=3)
            ax.set_axisbelow(True);ax.grid(color='#dce6e8',lw=.65)
            ax.axvline(100,color='#91a4ad',lw=.8,ls=':',zorder=1.7)
        plt.setp(axes[-1].get_xticklabels(),rotation=43,ha='right',rotation_mode='anchor')
        for ext in ('png','pdf'):fig.savefig(out/f'{stem}.{ext}',dpi=175)
        plt.close(fig)
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.09,row_heights=[.56,.44])
    for m in MODELS:
        for l,c,_,shape in SERIES:
            rs=groups[m,l]
            for idx,key in [(1,'stable_req_s'),(2,'gpu_busy_pct')]:
                custom=[[float(r['stable_req_s']),float(r['gpu_busy_pct']),int(r['max_inflight']),int(r['batch_cap']),
                         int(r['contributing_runs']),int(r['total_runs'])] for r in rs]
                fig.add_trace(go.Scatter(x=[float(r['p99_target_ms']) for r in rs],y=[float(r[key]) for r in rs],
                    mode='markers',name=f'{l:,} tokens',legendgroup=f'{m}-{l}',showlegend=idx==1,visible=m=='S',
                    marker=dict(symbol=shape,color=c,size=8),customdata=custom,
                    hovertemplate=f'{l:,} tokens'+' · %{x:g} ms · %{customdata[0]:,.2f} req/s · %{customdata[1]:.1f}% GPU busy'
                         +'<br>request limit %{customdata[2]} · batch cap %{customdata[3]} · %{customdata[4]}/%{customdata[5]} jointly support this rate<extra></extra>'),row=idx,col=1)
    fig.update_layout(template='plotly_white',height=780,margin=dict(t=130,b=80,l=90,r=30),
                      title=dict(text='Full recompute throughput and GPU busy time',x=.04,y=.97),
                      updatemenus=[dict(x=0,y=1.17,buttons=[dict(label=f'Model {m}',method='update',args=[{'visible':[k==m for k in MODELS for _ in SERIES for _ in range(2)]}]) for m in MODELS])],
                      legend=dict(orientation='h',x=.17,y=1.15),hovermode='closest')
    fig.update_xaxes(type='log',range=[-.66,3.37],tickvals=ORIGINAL,ticktext=[f'{v:g}' for v in ORIGINAL],tickangle=-45)
    fig.update_xaxes(title_text='p99 latency budget (ms)',row=2,col=1)
    fig.update_yaxes(title_text='Stable requests/s per GPU',type='log',row=1,col=1)
    fig.update_yaxes(title_text='GPU busy (%)',range=[-3,103],row=2,col=1)
    fig.write_html(out/'serving_capacity_by_p99.html',include_plotlyjs=True,config=dict(displaylogo=False,responsive=True))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);plots(ap.parse_args().out)
