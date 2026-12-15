"""Export physically timed ranges, aligned CTA/SM timelines and matched-control sensitivity."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median,mean
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import patch

COLORS={'ready':'#bf522e','post':'#a47c4c','candidate':'#b9ccd7','gate':'#cf9471','convert':'#ad5ab5','dsm':'#de9d14',
        'wait':'#e9a32a','qk':'#125473','pv':'#258b86','math':'#5e66ab','private':'#c14c8a','sched':'#acb7bb'}
def typ(k):
    if k.startswith('helper_first'):return None
    if k.startswith('owner_ready'):return 'ready'
    if k.startswith('owner_'):return 'post'
    if k.startswith('candidate'):return 'candidate'
    if k=='helper_gate':return 'gate'
    if k=='helper_load_convert_store':return 'convert'
    if k.startswith('helper_DSM'):return 'dsm'
    if k.startswith('consumer_wait'):return 'wait'
    if k.endswith('scheduler'):return 'sched'
    if k.startswith('consumer_QK'):return 'qk'
    if k.startswith('consumer_PV'):return 'pv'
    if k.startswith('private'):return 'private'
    if k.startswith('consumer_scale'):return 'math'
    raise ValueError(k)
def csvs(path,rows):
    if not rows:return
    with (gzip.open(path,'wt',newline='') if path.suffix=='.gz' else path.open('w',newline='')) as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def exports(raw,model,h):
    size=128 if model=='S' else 64
    meta=[]; events=[]
    for f in sorted(raw.glob(f'{model}-h{h}-r*.npz')):
        with np.load(f) as obj:
            rep,cluster=map(int,(obj['rep'],obj['cluster']))
            for layer,data in enumerate(obj['trace']):
                ctas=data[patch.HEAD:patch.HEAD+patch.META*patch.CTAS].reshape(patch.CTAS,patch.META)
                base=ctas[:,1].min()
                for cta,(sm,start,last0,last1,last2,end,_,_) in enumerate(ctas):
                    owner=cta%8 < (4 if cta//8==0 else 2)
                    common=dict(model=model,H=h,rep=rep,probed_cluster=cluster,layer=layer,cta=cta,
                                cluster=cta//8,rank=cta%8,sm=int(sm)-1,owner=int(owner))
                    meta.append(dict(**common,start_ns=int(start),end_ns=int(end),base_ns=int(base),
                                     role0_done_ns=int(last0),wg1_done_ns=int(last1),wg2_done_ns=int(last2)))
                if cluster>=15: continue
                e=data[patch.HEAD+patch.META*patch.CTAS:].reshape(8,3,patch.ROWS,len(patch.OPS),3)
                for rank,role,nb,op in zip(*np.nonzero(e[:,:,:,:,0])):
                    start,end,aux=map(int,e[rank,role,nb,op])
                    cta=8*cluster+rank; owner=rank<(4 if cluster==0 else 2)
                    name=patch.OPS[op]
                    if end and end<start:raise ValueError((name,start,end))
                    if not end and not name.startswith('helper_first_'):raise ValueError((name,'missing closing timestamp'))
                    if nb*size>=h+1024:raise ValueError('Tile outside workload')
                    if name.startswith('helper'): actor=('helper queue worker' if 'DSM' not in name else 'helper peer '+name[-1]+' sender')
                    elif role>0:actor='math warpgroup '+str(role)
                    else:actor='owner producer'
                    events.append(dict(model=model,H=h,rep=rep,probed_cluster=cluster,layer=layer,cta=int(cta),
                        sm=int(ctas[cta,0])-1,rank=int(rank),owner=int(owner),role=int(role),actor=actor,
                        tile=int(nb),plane=(('K' if role==0 else 'V') if not owner else ('K' if name.endswith('_K') else 'V' if name.endswith('_V') else '')),
                        region='history' if nb*size<h else 'candidate',row0=int(nb*size),row1=int((nb+1)*size-1),
                        op=name,start_ns=start,end_ns=end,duration_us=(end-start)/1000 if end else 0,
                        offset_us=(start-int(base))/1000,spin_count=aux if name=='owner_ready_read' else 0))
    return meta,events
def groups(rows,keys):
    out=defaultdict(list)
    for x in rows:out[tuple(x[k] for k in keys)].append(x)
    return out
def loadjson(path):return [json.loads(line) for line in path.read_text().splitlines()]
def plot(pdf,out,model,h,layerrows,events,meta):
    # Median active-probe layer for cluster zero, which contains four distinct Q-tile owners.
    samples=[r for r in layerrows if r['probed_cluster']==0]
    middle=median(r['instrumented_layer_us'] for r in samples)
    sample=min(samples,key=lambda r:abs(r['instrumented_layer_us']-middle))
    rep,layer,span=sample['rep'],sample['layer'],sample['instrumented_layer_us']
    mm=[d for d in meta if (d['rep'],d['layer'])==(rep,layer)]
    ee=[d for d in events if (d['rep'],d['layer'])==(rep,layer)]
    cm={d['cta']:d for d in mm}
    fig=plt.figure(figsize=(12,8.6),layout='constrained')
    gs=fig.add_gridspec(3,1,height_ratios=[1.15,1.55,1.05])
    ax=fig.add_subplot(gs[0]);low=fig.add_subplot(gs[1]);zoom=fig.add_subplot(gs[2])
    fig.suptitle(f'Model {model}   ·   B1   ·   {h:,} history   ·   1,024 candidates',ha='left',x=.11,fontsize=17,fontweight='bold')
    base=mm[0]['base_ns']
    def t(n):return (n-base)/1000
    for r in mm:
        end=r['end_ns']
        ax.plot([t(r['start_ns']),t(end)], [r['sm']]*2,c='#1d6c88' if r['owner'] else '#c0b7aa',lw=1.15,solid_capstyle='butt')
    ax.set(xlabel='Time from earliest CTA timestamp (µs)',ylabel='Physical SM ID',yticks=list(range(0,max(x["sm"] for x in mm)+1,32)),ylim=(-3,max(x["sm"] for x in mm)+4),xlim=(0,span*1.01))
    ax.set_title(f'All 120 CTAs on physical SMs    ·    layer {layer} (zero indexed), replay {rep}',loc='left',fontsize=11)
    ax.legend(handles=[Patch(color='#1d6c88',label='32 output owners'),Patch(color='#c0b7aa',label='88 decoder helpers')],loc='upper right',fontsize=8,ncol=2)
    # All helper phases for rank-0 requests; separate each helper CTA so segments never hide one another.
    owner_rank=3 if h==512 else 0
    def lane(e):
        if e['owner']:
            if e['rank']!=owner_rank:return None
            return e['role']
        if e['op'].startswith('helper_first') or (e['op'].startswith('helper_DSM') and int(e['op'][-1])!=owner_rank):return None
        # DSM sender issues K or V in the sending helper; arrival is the owner's barrier.
        return 3+e['rank']-4
    def draw(axis,sel,limits,zoomed=False):
        for e in sel:
            y=lane(e); c=typ(e['op'])
            if y is None or c is None:continue
            start=e['offset_us'];end=start+e['duration_us'];col=COLORS[c]
            if end<limits[0] or start>limits[1]:continue
            if c=='dsm':
                axis.plot([start],[y+.24],marker='v',ms=4,c=col,linestyle='none',zorder=5)
                if zoomed and limits[0] <= start <= limits[1]:
                    axis.text(start,y+.02,f"H{e['tile']} {e['plane']}",fontsize=6.3,ha='center',va='bottom',clip_on=True,color='#815800')
                continue
            if end>start:
                axis.broken_barh([(start,end-start)],(y-.22,.44),facecolors=col,edgecolors='none')
            if zoomed and y==1 and e['op']=='consumer_QK_issue':
                axis.text(start,y-.28,f"{'H' if e['region']=='history' else 'C'}{e['tile'] if e['region']=='history' else e['tile']-h//(128 if model=='S' else 64)}",
                         fontsize=7,ha='left',va='bottom',color='#13475c')
        labels=['Owner · producer','Owner · math WG1','Owner · math WG2']+[f'Helper CTA {i} · SM {cm[i]["sm"]}' for i in range(4,8)]
        axis.set(yticks=range(7),yticklabels=labels,ylim=(6.6,-.7),xlim=limits)
        axis.set_xlabel('Time from earliest CTA timestamp (µs)')
        axis.tick_params(axis='y',labelsize=8)
    draw(low,ee,(0,span*1.01))
    low.set_title(f'Cluster 0    ·    owner CTA {owner_rank} on SM {cm[owner_rank]["sm"]} and its four helper CTAs',loc='left',fontsize=11)
    qk=sorted([e for e in ee if e['rank']==owner_rank and e['role']==1 and e['op']=='consumer_QK_issue' and e['region']=='history'],key=lambda v:v['offset_us'])
    windows=[qk[0]['offset_us']-1.4,qk[min(3,len(qk)-1)]['offset_us']+1.0]
    for axis in (ax,low,zoom):
        axis.spines[['top','right']].set_visible(False);axis.grid(axis='x',color='#d9e1e4',linewidth=.5);axis.set_axisbelow(True)
    low.axvspan(*windows,color='#7295a1',alpha=.10)
    draw(zoom,ee,windows,True)
    zoom.set_title('First consumed history tiles    ·    H labels give zero-based history tile IDs',loc='left',fontsize=11)
    legend=[('ready','RDMA acquire'),('post','Owner slot/post'),('candidate','Candidate TMA issue'),('gate','Helper gate'),('convert','Load/decode/store'),('dsm','DSM issue ▾'),('wait','K/V stage wait'),('qk','QK issue/wait'),('pv','PV issue/wait'),('math','Mask/SiLU/cast'),('sched','WG scheduling')]
    if any(e['op'].startswith('private') for e in ee):legend.append(('private','Private supply/expand'))
    fig.legend(handles=[Line2D([],[],marker='v',color=COLORS[k],linestyle='none',label='DSM issue') if k=='dsm' else Patch(color=COLORS[k],label=name) for k,name in legend],loc='outside lower center',ncol=6,frameon=False,fontsize=8)
    for ext in ('png','pdf'):
        fig.savefig(out/f'{model}-B1-H{h}-timeline.{ext}',dpi=170)
    pdf.savefig(fig);plt.close(fig)
    return {'model':model,'H':h,'rep':rep,'layer':layer,'probed_cluster':0,'owner_cta':owner_rank}
def main(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    all_events=[];all_meta=[];layers=[];roles=[];summary=[];selected=[]
    with PdfPages(out/'attention-timelines.pdf') as pdf:
        for model in 'SM':
            stock={r['H']:r for r in loadjson(raw/f'{model}-0.jsonl')}
            traced={r['H']:r for r in loadjson(raw/f'{model}-1.jsonl')}
            for h in (512,1024,2048):
                meta,events=exports(raw,model,h)
                if not events:raise ValueError((model,h,'no data'))
                sr,tr=stock[h],traced[h]
                if sr['score_sha256']!=tr['score_sha256'] or sr['reference_digests']!=tr['reference_digests'] or len(tr['reference_digests'])!=8:raise ValueError('Stock/instrumented score mismatch')
                ss=json.loads((raw/f'{model}-h{h}-samples.json').read_text())
                if [r['score_sha256'] for r in ss]!=sr['reference_digests']:raise ValueError('A sampled operation trace changed an output')
                all_events.extend(events);all_meta.extend(meta)
                case_layers=[]
                for (rep,cluster,layer),cts in groups(meta,['rep','probed_cluster','layer']).items():
                    if len(cts)!=120 or sum(r['owner'] for r in cts)!=32 or len(set(r['sm'] for r in cts))!=120:raise ValueError('Wrong CTA census')
                    earliest=min(x['start_ns'] for x in cts);last=max(x['end_ns'] for x in cts)
                    row=dict(model=model,H=h,rep=rep,probed_cluster=cluster,layer=layer,
                        instrumented_layer_us=(last-earliest)/1000,last_cta=max(cts,key=lambda x:x['end_ns'])['cta'])
                    case_layers.append(row)
                layers.extend(case_layers)
                for key,items in groups(events,['rep','probed_cluster','layer','cta','sm','role','actor','region','op']).items():
                    rep,cluster,layer,cta,sm,role,actor,region,op=key
                    roles.append(dict(model=model,H=h,rep=rep,cluster=cluster,layer=layer,cta=cta,sm=sm,role=role,actor=actor,
                                      region=region,op=op,tiles=len(items),sum_us=sum(e['duration_us'] for e in items),
                                      spins=sum(e['spin_count'] for e in items),multiple_spins=sum(e['spin_count']>1 for e in items)))
                selected.append(plot(pdf,out,model,h,case_layers,events,meta))
                samples=[r for r in ss if r['cluster']<15]
                summary.append(dict(model=model,H=h,producer=sr['producer'],controls=sr['n'],stock_mean_us=sr['host_mean_ms']*1000,
                    envelope_only_mean_us=tr['host_mean_ms']*1000,sampled_gpu_median_us=median(r['gpu_us'] for r in samples),
                    sample_host_median_us=median(r['host_us'] for r in samples),
                    median_layer_envelope_us=median(r['instrumented_layer_us'] for r in case_layers if r['probed_cluster']==15),
                    median_layer_sampled_us=median(r['instrumented_layer_us'] for r in case_layers if r['probed_cluster']<15),
                    score_banks_verified=8,release_hash=sr['binary_sha256'],trace_hash=tr['binary_sha256']))
    csvs(out/'attention-range-events.csv.gz',all_events);csvs(out/'cta-sm-envelope.csv.gz',all_meta)
    csvs(out/'attention-layer-spans.csv',layers);csvs(out/'per-lane-operation-sums.csv.gz',roles)
    csvs(out/'probe-calibration.csv',summary);csvs(out/'selected-traces.csv',selected)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('raw',type=Path);ap.add_argument('out',type=Path)
    a=ap.parse_args();main(a.raw,a.out)
