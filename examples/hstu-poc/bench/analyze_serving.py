"""Derive repeat-supported serving capacity from measured runs; render S/M/L curves."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

MODELS = ('S','M','L')
LENGTHS = (1024,4096,8192,16384,32768)
TARGETS = (.25,.5,.75,1,1.5,2,3,4,5,7.5,10,15,20,30,50,75,100,150,200,300,500,750,1000,1500,2000)
COLS = ('model','tokens','mode','p99_target_ms','stable_req_s','offered_req_s','max_inflight','batch_cap',
        'passing_runs','total_runs','joint_support','median_p99_ms','mean_batch','measured_requests','status')

def groups(data, models=MODELS, lengths=LENGTHS):
    by=defaultdict(list)
    for model in models:
        for length in lengths:
            for mode in ('t4s','fused'):
                d=data/f'{model}-{length}'/mode
                for path in sorted(d.glob('*-f*.json')):
                    r=json.loads(path.read_text())
                    if r['phase']=='screen': continue
                    by[(model,length,mode,r['frac'],r['x'],r['bmax'])].append(r)
    return by

def frontiers(by):
    points=defaultdict(list)
    for (model,length,mode,f,x,b),rs in by.items():
        if len(rs)!=5 or len({r['seed'] for r in rs})!=5: continue
        # B=1 with X>1 is an independently operated control, outside the tuned auto envelope.
        if mode=='t4s' and b==1 and x!=1: continue
        valid=[r for r in rs if r['stable'] and r['errors']==0]
        if len(valid)<3: continue
        # A point must be supported jointly in both latency and achieved throughput
        # by at least 3 of the same 5 trials. The 3rd highest throughput is that bound.
        for target in sorted({r['p99'] for r in valid}):
            ok=sorted([r for r in valid if r['p99']<=target],key=lambda r:-r['achieved'])
            if len(ok)<3: continue
            cap=ok[2]['achieved']
            points[(model,length,mode)].append(dict(stable_req_s=cap,offered_req_s=rs[0]['offered'],
                max_inflight=x,batch_cap=b,passing_runs=len(ok),total_runs=5,joint_support=3,
                median_p99_ms=median(r['p99'] for r in ok[:3]),
                mean_batch=median(r['mean_batch'] for r in ok[:3]),
                measured_requests=sum(r['n'] for r in rs),threshold=target))
    return points

def envelope(points):
    changes=[]
    for p in sorted(points,key=lambda p:(p['threshold'],-p['stable_req_s'])):
        if not changes or p['stable_req_s']>changes[-1]['stable_req_s']:
            changes.append(p)
    return changes

def write_csv(path,rows,cols=None):
    rows=list(rows)
    if not rows: return
    keys=cols or list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=keys,extrasaction='ignore')
        w.writeheader();w.writerows(rows)

def confirmation_rows(by):
    runs=[]
    for k,rs in by.items():
        m,l,mode,_,_,_=k
        for r in rs:
            runs.append(dict(model=m,tokens=l,mode=mode,**{key:r[key] for key in
                ('phase','frac','offered','achieved','x','bmax','seed','stable','errors','p99','p99_first','p99_last',
                 'p50','max_ms','n','sent','completed','peak_active','mean_batch','duration','warmup','drift_limit_ms')}))
    return runs

def summarize(data,out):
    by=groups(data); points=frontiers(by); tables=[]; edges=[]
    runs=confirmation_rows(by)
    for m in MODELS:
        for l in LENGTHS:
            for mode in ('t4s','fused'):
                ps=points[m,l,mode]; curve=envelope(ps)
                for p in curve: edges.append(dict(model=m,tokens=l,mode=mode,p99_target_ms=p['threshold'],**p))
                measured=any(k[:3]==(m,l,mode) and len(rs)==5 for k,rs in by.items())
                for t in TARGETS:
                    qualified=[p for p in ps if p['threshold']<=t]
                    best=max(qualified,key=lambda p:(p['stable_req_s'],p['threshold'])) if qualified else {}
                    tables.append(dict(model=m,tokens=l,mode=mode,p99_target_ms=t,
                              status='supported' if best else ('no qualifying measured rate' if measured else 'unmeasured'),**best))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'capacity_by_target.csv',tables,COLS)
    write_csv(out/'capacity_breakpoints.csv',edges,COLS[:-1])
    write_csv(out/'confirmation_runs.csv',runs)
    return tables,edges,runs

def plot(out,edges):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    colors=['#2671a5','#c67714','#208066','#ae4977','#64559c']
    fig,axes=plt.subplots(1,3,figsize=(14,4.9),sharex=True,sharey=True)
    for ax,m in zip(axes,MODELS):
        for color,l in zip(colors,LENGTHS):
            ps=[p for p in edges if p['model']==m and p['tokens']==l and p['mode']=='t4s' and p['p99_target_ms']<=2000]
            if not ps: continue
            xs=[p['p99_target_ms'] for p in ps];ys=[p['stable_req_s'] for p in ps]
            ax.step(xs+[2000],ys+[ys[-1]],where='post',color=color,lw=1.7,label=f'{l//1024}k')
            ax.scatter(xs[0],ys[0],s=27,color=color,zorder=3)
        ax.set(xscale='log',yscale='log',title=f'Model {m}',xlabel='p99 latency target (ms)')
        ax.set_xlim(.25,2000); ax.grid(True,which='major',alpha=.23)
        ax.axvline(100,color='#888888',ls=':',lw=1)
        ax.set_xticks([1,10,100,1000]);ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
    axes[0].set_ylabel('Largest supported throughput (requests/s)')
    hs,ls=axes[0].get_legend_handles_labels()
    fig.legend(hs,ls,title='History tokens (k = 1,024)',loc='lower center',ncol=5,frameon=False)
    fig.suptitle('Remote KV fetch with per-tile CPU verbs and server-side auto-batching',fontweight='bold')
    fig.tight_layout(rect=[0,.16,1,.94])
    fig.savefig(out/'serving_capacity.png',dpi=200,bbox_inches='tight')
    fig.savefig(out/'serving_capacity.pdf',bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('data',type=Path);ap.add_argument('output',type=Path)
    ap.add_argument('--plot',action='store_true')
    a=ap.parse_args()
    _,e,r=summarize(a.data,a.output)
    if a.plot and e: plot(a.output,e)
    print(f'{len(r)} confirmation runs, {len(e)} measured curve breakpoints')
