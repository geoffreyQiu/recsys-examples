import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from plot_recompute import SERIES


def render(out):
    with (out/'capacity.csv').open() as fp: rows=list(csv.DictReader(fp))
    fig,axes=plt.subplots(3,2,figsize=(14,9),sharex=True)
    fig.subplots_adjust(left=.075,right=.985,top=.82,bottom=.095,hspace=.34,wspace=.20)
    fig.text(.075,.95,'High-load B=1 serving under a p99 budget',size=20,weight='bold')
    fig.text(.075,.909,'Markers show capacity with the new senders. Thin lines show the previous random-arrival workload.',size=11)
    handles=[Line2D([],[],ls='none',color=c,marker=shape,label=f'{n:,}') for n,c,shape,_ in SERIES]
    fig.legend(handles=handles,ncol=6,bbox_to_anchor=(.157,.888),loc='upper left',frameon=False)
    fig.text(.075,.857,'History tokens',weight='bold')
    ticks=[.25,.5,1,2,5,10,20,50,100,200,500,1000,2000]
    for row,m in enumerate('SML'):
        for col,quantity in enumerate(('rate','busy')):
            ax=axes[row,col]
            for n,color,shape,_ in SERIES:
                grp=[x for x in rows if x['model']==m and int(x['tokens'])==n]
                for arm in ('previous','best'):
                    selected=[x for x in grp if x[arm+'_'+quantity]]
                    x=[float(r['budget_ms']) for r in selected]
                    y=[float(r[arm+'_'+quantity]) for r in selected]
                    if arm=='previous':ax.plot(x,y,color=color,lw=.85,alpha=.58)
                    else:ax.scatter(x,y,color=color,marker=shape,s=13,edgecolors='none',zorder=3)
            if col==0:ax.set_yscale('log')
            else:ax.set_ylim(-3,104);ax.set_yticks([0,25,50,75,100])
            ax.set_title('Model '+m+'   ·   '+('Stable requests/s per GPU' if col==0 else 'GPU busy at the selected throughput (%)'),loc='left',size=11,weight='bold')
            ax.set_xscale('log');ax.set_xlim(.22,2250);ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
            ax.tick_params(labelsize=8);ax.grid(alpha=.17);ax.set_axisbelow(True)
            ax.spines[['top','right']].set_visible(False)
            if row==2:ax.set_xlabel('p99 budget (ms)')
    fig.text(.075,.022,'Each marker requires a stable rate and a passing pooled and per-stream p99 in at least three of five error-free runs.',size=10,color='#42535d')
    fig.savefig(out/'high_load_curves.png',dpi=160)
    fig.savefig(out/'high_load_curves.pdf')
    plt.close(fig)


def interactive(out):
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots
    with (out/'capacity.csv').open() as fp:rows=list(csv.DictReader(fp))
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.10)
    colors={'previous':'#84939a','refill':'#247a62','paced':'#3d60ad','best':'#a45712','mostbusy':'#90487d'}
    names={'previous':'Previous random arrivals','refill':'Completion-driven','paced':'Independent paced',
           'best':'Highest supported throughput','mostbusy':'Highest repeat-supported GPU busy'}
    menus=[]
    for i,(model,length) in enumerate((m,n) for m in 'SML' for n,*_ in SERIES):
        group=[r for r in rows if r['model']==model and int(r['tokens'])==length]
        for tag in names:
            selected=[r for r in group if r[tag+'_rate']]
            for j,suffix in enumerate(('rate','busy')):
                fig.add_trace(go.Scatter(x=[float(r['budget_ms']) for r in selected],
                    y=[float(r[tag+'_'+suffix]) for r in selected],name=names[tag],mode='markers',visible=i==0,
                    legendgroup=tag,showlegend=j==0,marker=dict(color=colors[tag],size=7,
                    symbol='circle-open' if tag in ('previous','mostbusy') else 'diamond' if tag=='best' else 'circle'),
                    customdata=[[r.get(tag+'_profile',''),float(r[tag+'_rate']),float(r[tag+'_busy'])] for r in selected],
                    hovertemplate='%{x:g} ms · %{customdata[1]:,.2f} req/s · %{customdata[2]:.2f}% busy<br>%{customdata[0]}<extra>'+names[tag]+'</extra>'),row=j+1,col=1)
        menus.append(dict(label=f'{model} · {length:,} history',method='update',args=[{'visible':[k==i for k in range(18) for _ in range(10)]}]))
    fig.update_layout(template='plotly_white',height=820,margin={'t':155},title='High-load B=1 full-recompute serving',
                      legend=dict(orientation='h',y=1.14),updatemenus=[dict(buttons=menus,x=0,y=1.27)])
    fig.update_xaxes(type='log');fig.update_xaxes(title='p99 budget (ms)',row=2,col=1)
    fig.update_yaxes(type='log',title='Stable requests/s',row=1,col=1);fig.update_yaxes(range=[-3,103],title='GPU busy (%)',row=2,col=1)
    fig.write_html(out/'high_load_curves.html',include_plotlyjs=True,config={'displaylogo':False})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    out=p.parse_args().out
    render(out)
    interactive(out)
