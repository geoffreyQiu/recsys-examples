"""Render threshold-by-threshold foreground capacity and its associated GPU busy fraction."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker as mt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plot_recompute import SERIES,MODELS

def render(out):
    with (out/'capacity.csv').open() as f:rows=list(csv.DictReader(f))
    groups={(m,l):[r for r in rows if r['model']==m and int(r['tokens'])==l] for m in MODELS for l,*_ in SERIES}
    fig,axes=plt.subplots(3,2,figsize=(14,9),sharex=True)
    fig.subplots_adjust(left=.076,right=.985,top=.817,bottom=.103,hspace=.37,wspace=.22)
    fig.text(.076,.948,'Full recompute serving under a common p99 budget',size=20,weight='bold')
    fig.text(.076,.903,'Solid markers show tuned results. Open circles show budgets reached only by stock. Thin lines show the previous study.',size=11,color='#42535d')
    handles=[Line2D([],[],ls='none',marker=s,color=c,label=f'{l:,}') for l,c,s,_ in SERIES]
    fig.legend(handles=handles,ncol=6,title=None,bbox_to_anchor=(.162,.878),loc='upper left',frameon=False,borderaxespad=0)
    fig.text(.076,.856,'History tokens',weight='bold',size=10)
    ticks=[.25,.5,1,2,5,10,20,50,100,200,500,1000,2000]
    for mi,m in enumerate(MODELS):
        for j,(k,yl) in enumerate([('rate','Stable requests/s per GPU'),('busy','GPU busy (%)')]):
            ax=axes[mi,j]
            for l,c,shape,_ in SERIES:
                g=groups[m,l]
                prior=[r for r in g if r['prior_'+k]]
                new=[r for r in g if r['opt_'+k]]
                ax.plot([float(r['p99_budget_ms']) for r in prior],[float(r['prior_'+k]) for r in prior],lw=.9,color=c,alpha=.6)
                ax.scatter([float(r['p99_budget_ms']) for r in new],[float(r['opt_'+k]) for r in new],s=12,marker=shape,color=c,edgecolor='none',zorder=3)
                stock=[r for r in g if r['control_rate'] and not r['opt_rate']]
                ax.scatter([float(r['p99_budget_ms']) for r in stock],[float(r['control_'+k]) for r in stock],
                           s=17,marker='o',facecolors='white',edgecolors=c,linewidths=.8,zorder=4)
            if not j:ax.set_yscale('log')
            else:ax.set_ylim(-4,104);ax.set_yticks([0,25,50,75,100])
            ax.set_title('Model '+m+'   ·   '+yl,loc='left',size=11,weight='bold')
            ax.set_xscale('log');ax.set_xlim(.22,2250);ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v,_:f'{v:g}'))
            ax.tick_params(axis='both',labelsize=8);ax.grid(alpha=.2);ax.set_axisbelow(True)
            ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
            if mi==2:ax.set_xlabel('p99 budget (ms)')
    fig.text(.076,.025,'Each new point passes pooled and per-stream p99, zero output errors, and the repeat-supported throughput test.',size=10,color='#42535d')
    for ext in ('png','pdf'):fig.savefig(out/('foreground_curves.'+ext),dpi=160)
    plt.close(fig)
    interactive=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.09)
    buttons=[]
    histories=[(m,l,c,sh) for m in MODELS for l,c,_,sh in SERIES]
    for i,(m,l,c,sh) in enumerate(histories):
        for name,label,symbol,color in [('prior','Published baseline','circle-open','#6f7e85'),('control','Paired stock control','square-open','#5f61a1'),
                                       ('paired_opt','Tuned on paired load grid','diamond-open','#208066'),('opt','Tuned on full grid',sh,c)]:
            rr=[r for r in groups[m,l] if r[name+'_rate']]
            for j,key in enumerate(('rate','busy')):
                x=[float(r['p99_budget_ms']) for r in rr]
                y=[float(r[name+'_'+key]) for r in rr]
                custom=[[float(r[name+'_rate']),float(r[name+'_busy']),r.get(name+'_scheduler',''),r.get(name+'_mode',''),
                         r.get(name+'_supporting_runs',''),r.get(name+'_total_runs','')] for r in rr]
                interactive.add_trace(go.Scatter(x=x,y=y,mode='markers',name=label,legendgroup=label,showlegend=j==0,visible=i==0,
                    marker=dict(symbol=symbol,color=color,size=8),customdata=custom,
                    hovertemplate='%{x:g} ms · %{customdata[0]:,.2f} req/s · %{customdata[1]:.1f}% GPU busy<br>%{customdata[3]} %{customdata[2]}<extra>'+label+'</extra>'),row=j+1,col=1)
        buttons.append(dict(label=f'{m} · {l:,} tokens',method='update',args=[{'visible':[k==i for k in range(18) for _ in range(8)]}]))
    interactive.update_layout(template='plotly_white',height=780,margin=dict(t=135,r=30,b=65,l=80),
                         title='Full recompute foreground serving',legend=dict(orientation='h',x=.18,y=1.14),
                         updatemenus=[dict(buttons=buttons,x=0,y=1.18)])
    interactive.update_xaxes(type='log',tickvals=ticks,ticktext=[f'{v:g}' for v in ticks],tickangle=-35)
    interactive.update_xaxes(title_text='p99 budget (ms)',row=2,col=1)
    interactive.update_yaxes(type='log',title_text='Stable requests/s per GPU',row=1,col=1)
    interactive.update_yaxes(range=[-3,103],title_text='GPU busy (%)',row=2,col=1)
    interactive.write_html(out/'foreground_curves.html',include_plotlyjs=True,config=dict(displaylogo=False,responsive=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);render(p.parse_args().out)
