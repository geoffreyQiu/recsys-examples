"""Publish per-CTA/SM intervals, per-warpgroup tile timings and sparse/stock controls."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from collections import defaultdict
from statistics import mean,median
import numpy as np
from prepare import CTAS,HEAD,META,OPS,TILES

MODES={0:'no-phase',1:'K/V stage waits',2:'scale/mask/SiLU/cast',3:'QK/PV issue and retirement',4:'warpgroup scheduler',5:'empty timer pair'}
CC={'consumer_K_wait':1,'consumer_V_wait':1,'mask_SiLU_cast':2,'QK_issue':3,'QK_retire':3,'PV_issue':3,'PV_retire':3,'WG_schedule':4}
def rows(p):
    with (gzip.open(p,'rt',newline='') if p.suffix=='.gz' else p.open(newline='')) as f:return list(csv.DictReader(f))
def save(p,data):
    if not data:raise ValueError(p)
    with (gzip.open(p,'wt',newline='') if p.suffix=='.gz' else p.open('w',newline='')) as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def groups(data,keys):
    g=defaultdict(list)
    for r in data:g[tuple(r[k] for k in keys)].append(r)
    return g
def publishing(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    meta=[];events=[];spans=[];sparse=[];stockt=[];walks=[]
    for m in 'SM':
      for h in (512,1024,2048):
        name=f'{m}-h{h}';nr=(h+1024)//128;bn=128 if m=='S' else 64;layers=3 if m=='S' else 8
        stock=json.loads((raw/f'{name}-stock.json').read_text());known=stock['bank_score_sha256']
        assert len(known)==len(set(known))==4
        for kind in ('detail','sparse'):
            arm=json.loads((raw/f'{name}-{kind}.json').read_text())
            assert arm['released_sha256']==stock['binary_sha256'] and arm['score_sha256']==stock['score_sha256']
            with np.load(raw/f'{name}-{kind}.npz') as npz:array=npz['traces']
            assert len(array)==len(arm['samples'])
            host=mean(arm['samples_host_us']);original=mean(stock['samples_host_us'])
            stockt.append(dict(model=m,H=h,kind=kind,job=arm['job'],gpu=arm['gpu'],stock_mean_us=original,probe_mode0_mean_us=host,
                probe_mode0_relative_pct=100*(host/original-1),independent_score_inputs=4,score_checked_replays=len(array),
                native_sha256=stock['binary_sha256'],probe_sha256=arm['binary_sha256']))
            for ss,a in zip(arm['samples'],array):
                rep,mode,q,bank=[ss[k] for k in ('rep','mode','q','bank')]
                assert ss['digest']==known[bank]
                for l,buf in enumerate(a):
                    k=dict(model=m,H=h,layer=l,rep=rep,query_probe=q)
                    v=buf[HEAD:HEAD+CTAS*META].reshape(CTAS,META)
                    assert (v[:,0]>0).all() and (v[:,1]>0).all()
                    assert int((v[:,2]>0).sum())==nr*4 and all((int(z[2])-1,int(z[3])-1)==(nr-1-c%nr,c//nr) for c,z in enumerate(v) if z[2])
                    ends=v[:,7:10].max(axis=1);assert (ends>=v[:,1]).all()
                    origin=int(v[:,1].min());last=int(ends.max());span=(last-origin)/1000
                    spans.append(dict(**k,kind=kind,mode=mode,bank=bank,entry_ns=origin,exit_ns=last,span_us=span,
                                      active_math_CTAs=int((v[:,2]>0).sum()),launched_CTAs=CTAS))
                    if kind=='detail':
                        for c,z in enumerate(v):
                            meta.append(dict(**k,cta=c,sm=int(z[0])-1,head=int(z[3])-1,query=int(z[2])-1,
                                entry_ns=int(z[1]),producer_end_ns=int(z[4]),wg1_math_end_ns=int(z[5]),wg2_math_end_ns=int(z[6]),exit_ns=int(ends[c]),
                                producer_exit_ns=int(z[7]),wg1_exit_ns=int(z[8]),wg2_exit_ns=int(z[9])))
                    if q<0:continue
                    c=nr-1-q;assert 0<=c<nr and v[c,2]==q+1
                    info={**k,'cta':c,'sm':int(v[c,0])-1,'head':0,'query':q}
                    # Recompute attention uses the entire history causal prefix for history queries,
                    # and one diagonal candidate rectangle plus all history tiles for candidate queries.
                    want=set(range(min(h,(q+1)*128)//bn))
                    if q*128>=h:want.update(range(q*128//bn,(q+1)*128//bn))
                    if kind=='sparse':
                        for wg in (1,2):
                            hx,cx=[int(x)/1000 for x in buf[4+2*(wg-1):6+2*(wg-1)]]
                            if mode in (1,2,3) and not hx>0:raise ValueError((info,mode,hx))
                            sparse.append(dict(**info,bank=bank,mode=mode,phase=MODES[mode],wg=wg,
                                history_us=hx,candidate_us=cx,total_us=hx+cx,native_visits=len(want),kernel_envelope_us=span))
                    elif mode:
                        e=buf[HEAD+CTAS*META:].reshape(3,TILES,len(OPS),2)
                        for wg in range(3):
                            for opid,op in enumerate(OPS):
                                tiles=set(np.nonzero(e[wg,:,opid,0])[0].astype(int))
                                on=(not wg and op.startswith('producer_')) or (wg and op in CC)
                                if on and tiles!=want:raise ValueError((info,op,wg,'actual tile walk',sorted(tiles),'expected',sorted(want)))
                                if not on and tiles:raise ValueError((op,tiles))
                                for tile in sorted(tiles):
                                    lo,hi=map(int,e[wg,tile,opid]);assert origin<=lo<=hi<=last
                                    region='history' if tile*bn<h else 'candidate'
                                    events.append(dict(**info,wg=wg,phase=op,region=region,tile=tile,row_lo=tile*bn,row_hi=(tile+1)*bn-1,
                                        start_ns=lo,end_ns=hi,duration_us=(hi-lo)/1000))
                            if wg>0:walks.append(dict(**info,wg=wg,history_tiles=sum(t*bn<h for t in want),
                                   candidate_tiles=sum(t*bn>=h for t in want),QK_tiles_verified=len(want),PV_tiles_verified=len(want)))
    for fname,rr in [('cta-sm.csv.gz',meta),('events.csv.gz',events),('sparse.csv.gz',sparse),
                     ('layer-spans.csv.gz',spans),('calibration.csv',stockt),('tile-walks.csv.gz',walks)]:save(out/fname,rr)
    table=[];bymode=groups(sparse,['model','H','query','mode'])
    detail_op=defaultdict(float)
    for e in events:
        if e['wg']>0:
            detail_op[(e['model'],e['H'],e['query'],CC[e['phase']],e['rep'],e['layer'],e['wg'],e['region'])]+=e['duration_us']
    for (m,h,q,mode),obs in bymode.items():
        if mode==0:continue
        reg=lambda name:mean(o[name] for o in obs)
        a=dict(model=m,H=h,query=q,query_region='history' if q*128<h else 'candidate',cta=obs[0]['cta'],mode=mode,phase=MODES[mode],
               sampled_WG_layer_walks=len(obs),native_key_tiles=obs[0]['native_visits'],sparse_total_us=reg('total_us'),
               sparse_history_us=reg('history_us'),sparse_candidate_us=reg('candidate_us'),sparse_layer_envelope_us=median(o['kernel_envelope_us'] for o in obs))
        for region in ('history','candidate'):
            dd=[x for k,x in detail_op.items() if k[:4]==(m,h,q,mode) and k[-1]==region]
            a['detail_'+region+'_us']=mean(dd) if dd else 0
        a['detail_total_us']=a['detail_history_us']+a['detail_candidate_us'];table.append(a)
    save(out/'phase-comparison.csv',table)
    producer=[]
    produced=defaultdict(lambda: defaultdict(float))
    for e in events:
        if e['wg']==0:
            k=tuple(e[t] for t in ('model','H','query','layer','rep'))
            produced[k][e['phase']]+=e['duration_us']
    for (m,h,q),rs in groups([dict(model=k[0],H=k[1],query=k[2],**dict(z)) for k,z in produced.items()],['model','H','query']).items():
        producer.append(dict(model=m,H=h,query=q,captured_walks=len(rs),
             **{n+'_us':mean(r[n] for r in rs) for n in OPS[:4]}))
    save(out/'producer-stages.csv',producer)

    per=[]
    for (m,h,kind),r in groups(spans,['model','H','kind']).items():
        for (mode,),z in groups(r,['mode']).items():
            per.append(dict(model=m,H=h,kind=kind,mode=mode,spans=len(z),median_us=median(x['span_us'] for x in z)))
    save(out/'kernel-probes.csv',per)
    print('Verified',len(meta),'physical CTA records,',len(events),'stage ranges,',len(walks),'tile walks and',len(sparse),'sparse WG measurements')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('raw',type=Path);a.add_argument('out',type=Path)
    o=a.parse_args();publishing(o.raw,o.out)
