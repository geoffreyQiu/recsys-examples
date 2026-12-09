import csv,os,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib import transforms
from matplotlib.ticker import MaxNLocator
F='verbs.t4s.tile'
def load(path):
    with path.open() as f:return list(csv.DictReader(f))
def main(out):
    cells=load(out/'cells.csv');t=load(out/'timelines_us.csv');layers=load(out/'layers_us.csv')
    idx=lambda v:(v['model'],int(v['B']),int(v['L']))
    k=('M',1,4096)
    primary=next(x for x in cells if idx(x)==k)
    tt={v['mode']:v for v in t if idx(v)==k}
    ll={m:[x for x in layers if idx(x)==k and x['mode']==m] for m in tt}
    plt.rcParams.update({'font.size':9.8,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
    pal={'GPU start':'#b1c1cb','Embed':'#397b75','UVQK':'#8278ab','KV / entry':'#b8ada2','Attention incl. waits':'#226da8','Output block':'#de9442','Head / gather':'#a8597b','Host observe':'#abc0c2','RDMA progress':'#348456'}
    fig,(a,b)=plt.subplots(2,1,figsize=(10.8,6),gridspec_kw={'height_ratios':[1.5,1]},layout='constrained')
    def seg(ax,y,t0,t1,color):
        ax.barh(y,max(0,t1-t0),left=t0,height=.55,color=color,linewidth=0)
    for j,m in enumerate(('recompute',F,'local')):
        row=tt[m];ly=ll[m];g0=float(row['graph_start_us']);g1=float(row['graph_end_us'])
        seg(a,j,0,g0,pal['GPU start']);seg(a,j,g0,float(ly[0]['uvqk_begin_us']),pal['Embed'])
        for r in ly:
            x=[float(r[n]) for n in ('uvqk_begin_us','uvqk_end_us','attention_begin_us','attention_end_us','finish_end_us')]
            for x0,x1,col in zip(x,x[1:],('UVQK','KV / entry','Attention incl. waits','Output block')):seg(a,j,x0,x1,pal[col])
            if x[3]-x[2]>72:
                a.text((x[2]+x[3])/2,j,'L'+str(int(float(r['layer']))),ha='center',va='center',color='white',fontsize=7.2)
        seg(a,j,float(ly[-1]['finish_end_us']),g1,pal['Head / gather']);seg(a,j,g1,float(row['traced_total']),pal['Host observe'])
    fetch=tt[F];wire=float(primary['wire_floor_us']);last=float(fetch['last_publication']);first=float(fetch['first_publication'])
    seg(a,3,0,first,pal['GPU start']);seg(a,3,first,last,pal['RDMA progress'])
    a.axvline(wire,color='#234238',linestyle='--',lw=1.1);a.set(yticks=range(4),yticklabels=['Full recompute','CPU verbs fetch','Local KV hit','NIC / worker'],xlabel='Time since request issue (µs)')
    a.annotate('Peak wire time',xy=(wire,3),xytext=(wire-55,2.54),ha='right',va='center',fontsize=8,color='#224b36')
    a.invert_yaxis();a.grid(axis='x',alpha=.16);a.set_axisbelow(True)
    a.set_title('A. Isolated request on the same H100, with eight HSTU layers',loc='left',weight='bold')
    colors=['#9b7252','#226da8','#477d64','#96929c']
    for j,m in enumerate(('recompute',F,'local')):
        r=tt[m];end=0
        for field,col in zip(('pre_replay','graph_replay_call','post_replay','event_ctor','event_record'),[colors[0],colors[1],colors[2],colors[3],colors[3]]):
            right=end+float(r[field]);seg(b,j,end,right,col);end=right
    for col in ('first_publication','native_first_post_end','native_post_rest_end'):
        x=float(fetch[col]);b.scatter(x,3,s=22,marker={'first_publication':'^','native_first_post_end':'o','native_post_rest_end':'s'}[col],color='#235b3c',zorder=3)
    b.set(yticks=range(4),yticklabels=['Full recompute','CPU verbs fetch','Local KV hit','Fetch milestones'],xlabel='Time since request issue (µs)')
    b.set_xlabel('Time since request issue (µs)     ● Layer 0 posted     ▲ First progress published     ■ All layers posted',fontsize=9)
    b.invert_yaxis();b.set_title('B. Host calls at the start of the same requests',loc='left',weight='bold');b.grid(axis='x',alpha=.16);b.set_axisbelow(True)
    a.legend(handles=[Patch(color=pal[k],label=k) for k in ['Embed','UVQK','Attention incl. waits','Output block','Head / gather','RDMA progress']],loc='lower center',bbox_to_anchor=(.49,1.14),ncol=6,frameon=False,fontsize=8.3)
    b.legend(handles=[Patch(color=x,label=y) for x,y in zip(colors,['pre_replay','graph replay','post_replay','event setup / record'])],loc='upper right',ncol=2,fontsize=8,frameon=False)
    fig.suptitle('Model M · 1 user · 4,096 history tokens · 256 candidates',weight='bold',fontsize=15)
    for ext in ('png','pdf'):fig.savefig(out/f'm4k-timeline.{ext}',dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(11.7,6.3),sharey='row',layout='constrained')
    for i,B in enumerate((1,8)):
        for j,c in enumerate(('S','M','L')):
            ax=axes[i,j];rs=sorted((r for r in cells if r['model']==c and int(r['B'])==B and r['fetch_us']),key=lambda r:int(r['L']))
            for field,color,style,label in [('fetch_us','#1567a0','o-','Measured fetch / recompute'),('wire_floor_us','#52876b','--','Payload floor / recompute')]:
                ax.plot([int(r['L'])/1024 for r in rs],[float(r[field])/float(r['recompute_us']) for r in rs],style,color=color,markersize=3,label=label)
            sub=[r for r in rs if r['ideal_tile_gpu_us']]
            ax.plot([int(r['L'])/1024 for r in sub],[float(r['ideal_tile_gpu_us'])/float(r['same_inputs_recompute_gpu_us']) for r in sub],'d',color='#ac631c',ms=4,label='Ideal tile gate / paired GPU recompute')
            ax.axhline(1,color='#333',lw=.85);ax.set_xscale('log',base=2);ax.set_xticks([.5,1,2,4,8,16,32],labels=['0.5','1','2','4','8','16','32'])
            ax.grid(alpha=.16);ax.set_title(f'{c}, B={B}');ax.yaxis.set_major_locator(MaxNLocator(5))
            if i==1:ax.set_xlabel('History (1,024 tokens)')
            if j==0:ax.set_ylabel('Latency ratio')
    fig.suptitle('Plain-run break-even · above 1 favors recompute',weight='bold',fontsize=14)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=9,frameon=False)
    for ext in ('png','pdf'):fig.savefig(out/f'break-even.{ext}',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    order=load(out/'same_graph_order.csv')
    for ax,b in zip(axes,(1,8)):
        sub=sorted((r for r in order if r['model']=='M' and int(r['B'])==b and 12288<=int(r['L'])<=18432),key=lambda r:int(r['L']))
        for stage,label,col,mark in [('blocked','Single-workflow blocks','#266d99','o'),('rotate','Alternating workflows','#a95a24','s')]:
            x=[int(r['L'])/1024 for r in sub]
            d=[(float(r[stage+'_fetch_host_us'])-float(r[stage+'_recompute_host_us']))/1000 for r in sub]
            lo=[float(r[stage+'_min_delta_us'])/1000 for r in sub];hi=[float(r[stage+'_max_delta_us'])/1000 for r in sub]
            ax.fill_between(x,lo,hi,color=col,alpha=.16,lw=0)
            ax.plot(x,d,marker=mark,lw=1.5,ms=4,color=col,label=label)
        ax.axhline(0,color='#343739',lw=1)
        ax.set_xlabel('History (1,024 tokens per user)');ax.set_title(f'Model M, B={b}');ax.grid(alpha=.15)
        ax.set_xticks(range(12,19));ax.set_ylabel('Fetch − recompute (ms)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    fig.suptitle('Same captured graphs and real remote KV · positive values favor recompute',fontsize=13,weight='bold')
    for ext in ('png','pdf'):fig.savefig(out/f'order-crossover.{ext}',dpi=160)
    plt.close(fig)
if __name__=='__main__':main(Path(sys.argv[1]))
