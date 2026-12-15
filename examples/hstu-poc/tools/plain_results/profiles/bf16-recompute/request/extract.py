"""Reconcile original-graph CUPTI timings, per-layer sparse events, plain clocks, and release controls."""
import argparse
import csv
import gzip
import json
from bisect import bisect_right
from collections import defaultdict,Counter
from pathlib import Path
from statistics import mean,median
import sqlite3


def save(path,rows):
    with (gzip.open(path,'wt',newline='') if path.suffix=='.gz' else path.open('w',newline='')) as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def load(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l]


def traces(db,raw_gpu):
    db.row_factory=sqlite3.Row
    names=dict(db.execute('select id,value from StringIds'))
    tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    windows=db.execute("select start,end,text,globalTid from NVTX_EVENTS where text like 'REQ|%' order by start").fetchall()
    starts=[r['start'] for r in windows]
    nodes=defaultdict(list);api=defaultdict(list)
    for table,typename in [('CUPTI_ACTIVITY_KIND_KERNEL','kernel'),('CUPTI_ACTIVITY_KIND_MEMCPY','memcpy'),('CUPTI_ACTIVITY_KIND_MEMSET','memset')]:
        if table not in tables:continue
        fields=('start,end,deviceId,streamId,graphNodeId,shortName,demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ'
                if typename=='kernel' else 'start,end,deviceId,streamId,graphNodeId')
        for r in db.execute('select '+fields+' from '+table):
            i=bisect_right(starts,r['start'])-1
            if i<0 or r['start']>=windows[i]['end']:continue
            assert r['end']<=windows[i]['end'] and r['graphNodeId']
            n=dict(start=r['start'],end=r['end'],stream=r['streamId'],node=r['graphNodeId'],type=typename,
                short=names[r['shortName']] if typename=='kernel' else typename,
                symbol=names[r['demangledName']] if typename=='kernel' else typename,
                grid='x'.join(str(r['grid'+s]) for s in 'XYZ') if typename=='kernel' else '',
                block='x'.join(str(r['block'+s]) for s in 'XYZ') if typename=='kernel' else '')
            nodes[i].append(n)
    for table in ('CUPTI_ACTIVITY_KIND_DRIVER','CUPTI_ACTIVITY_KIND_RUNTIME'):
        if table not in tables:continue
        for r in db.execute('select start,end,nameId,globalTid from '+table):
            i=bisect_right(starts,r['start'])-1
            if i>=0 and r['start']<windows[i]['end'] and r['globalTid']==windows[i]['globalTid']:
                api[i].append(dict(start=r['start'],end=r['end'],name=names[r['nameId']],type=table.rsplit('_',1)[-1]))
    props=[dict(r) for r in db.execute('select name,uuid,id,smCount,clockRate,memoryBandwidth,totalMemory,l2CacheSize,computeMajor,computeMinor from TARGET_INFO_GPU where uuid=?',(raw_gpu,))]
    assert len(props)==1
    data=[]
    for i,w in enumerate(windows):
        _,m,h,arm,trial=w['text'].split('|')
        assert arm=='recompute' and nodes[i]
        data.append((m,int(h),int(trial),w['start'],w['end'],sorted(nodes[i],key=lambda r:r['start']),api[i]))
    return data,props[0]


def assign(model,nodes):
    symbols=[n['symbol'].lower() for n in nodes]
    count={'S':3,'M':8}[model]
    att=[i for i,s in enumerate(symbols) if 'compute_attn' in s or 'attention_kernel' in s]
    gem=[i for i,s in enumerate(symbols) if i not in att and any(t in s for t in ('gemm','nvjet_','s168','xmma','sm90_x'))]
    if len(gem)!=2*count+3 or len(att)!=count:
        raise ValueError(f"{model} attention={att} GEMM={gem}: "+str([(i,s[:125]) for i,s in enumerate(symbols)]))
    pre=[max(i for i in range(gem[1+2*l]) if "norm" in symbols[i]) for l in range(count)]
    assert all("fillfunctor<int>" in symbols[i-1] for i in att)
    assert all('norm' in symbols[i] for i in pre), [(i,symbols[i]) for i in pre]
    last_gather=next(i for i in range(gem[2*count]+1,gem[-2]) if 'gather' in symbols[i] or 'index' in symbols[i])
    boundaries=[(0,'embedding',-1)]
    for l in range(count):
        boundaries.extend([(pre[l],'pre_attention_projection',l),(att[l]-1,'attention_setup',l),(att[l],'attention',l),(att[l]+1,'post_attention_projection',l)])
    boundaries.extend([(last_gather,'gather',-1),(last_gather+1,'head',-1)])
    assert sorted(boundaries)==boundaries and len({a for a,_,_ in boundaries})==len(boundaries)
    positions=[s[0] for s in boundaries]
    return [boundaries[bisect_right(positions,i)-1][1:] for i in range(len(nodes))]


def export(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    summaries=[];layer_rows=[];nodes_table=[];symbol_ids={};hostcalls=[]
    area=[];replay_rows=[];per_layer=[];plain=[];bracket_rows=[];hardware=[];summary_key={}
    phases=('embedding','pre_attention_projection','attention_setup','attention','post_attention_projection','gather','head')
    for m in 'SM':
        base=load(raw/f'{m}-plain.jsonl')
        windows=load(raw/f'{m}-brackets.jsonl')
        marked=load(raw/f'{m}-nodes.jsonl')
        for r in base:
            plain.extend(dict(model=m,B=1,H=r['H'],C=1024,block=r['block'],replay=j,host_us=1000*ms) for j,ms in enumerate(r['host_ms']))
        db=sqlite3.connect(f"file:{raw}/{m}-nodes.sqlite?mode=ro&immutable=1",uri=True)
        profiles,device=traces(db,base[0]['gpu'])
        hardware.append(dict(model=m,job=base[0]['job'],node=base[0]['nodes'],**device));db.close()
        for h in (512,1024,2048):
            index=dict(model=m,B=1,H=h,C=1024)
            stock=[r for r in base if r['H']==h]
            nums=[1000*a for r in stock for a in r['host_ms']]
            assert len(nums)==144
            qual={r['score_sha256'] for r in stock}
            assert len(qual)==1
            key=stock[0]
            events=next(r for r in windows if r['H']==h)
            annotated=next(r for r in marked if r['H']==h)
            assert events['score_sha256']==annotated['score_sha256']==key['score_sha256']
            bs=events['windows'];assert len(bs)==48 and all(len(w['layers'])==len(key['captured_layers']) for w in bs)
            for w in bs:
                bracket_rows.extend({**index,'replay':w['replay'],'host_us':w['host_us'],'event_us':w['event_us'],**l} for l in w['layers'])
            btime=median(sum(l['attention_us'] for l in w['layers']) for w in bs)
            grouped=[]; areas={}
            for mm,hh,trial,t0,t1,nodes,apis in profiles:
                if (m,h)!=(mm,hh):continue
                pre={**index,'replay':trial}
                roles=assign(m,nodes);stats=Counter();census=Counter()
                prev=t0; local_area=[];overlap=0.
                def interval(a,z,phase,l):
                    return {**pre,'phase':phase,'layer':l,'start_us':(a-t0)/1000,'end_us':(z-t0)/1000,'duration_us':(z-a)/1000}
                for j,(node,(phase,l)) in enumerate(zip(nodes,roles)):
                    a,z=node['start'],node['end']
                    assert z>=a
                    if a>prev:local_area.append(interval(prev,a,'graph_gaps' if j else 'host_before_gpu',-1))
                    item=interval(a,z,phase,l)
                    exclusive=interval(max(a,prev),max(prev,z),phase,l)
                    overlap+=item['duration_us']-exclusive['duration_us']
                    local_area.append(exclusive)
                    stats[phase]+=exclusive['duration_us'];census[phase,l]+=exclusive['duration_us']
                    sid=symbol_ids.setdefault(node['symbol'],len(symbol_ids)+1)
                    nodes_table.append(dict(**item,ordinal=j,symbol_id=sid,exclusive_us=exclusive['duration_us'],**{k:node[k] for k in ('short','type','grid','block','stream','node')}))
                    prev=max(prev,z)
                local_area.append(interval(prev,t1,'host_after_gpu',-1))
                dur=(t1-t0)/1000
                assert abs(sum(r['duration_us'] for r in local_area)-dur)<0.0001
                for r in local_area:
                    if r['phase'] not in phases:stats[r['phase']]+=r['duration_us']
                for ap in apis:
                    hostcalls.append(dict(**pre,name=ap['name'],type=ap['type'],start_us=(ap['start']-t0)/1000,end_us=(ap['end']-t0)/1000,duration_us=(ap['end']-ap['start'])/1000))
                grp={**pre,'profile_host_us':dur,'gpu_active_us':sum(stats[p] for p in phases),'simultaneous_node_us':overlap,**{p+'_us':stats[p] for p in (*phases,'graph_gaps','host_before_gpu','host_after_gpu')}}
                replay_rows.append(grp);areas[trial]=local_area
                for (p,l),d in census.items():per_layer.append({**pre,'phase':p,'layer':l,'active_us':d})
                if trial>0:grouped.append((grp,census))
            assert len(grouped)==11
            median_wall=median(row['profile_host_us'] for row,_ in grouped)
            medoid,cts=min(grouped,key=lambda ent:abs(ent[0]['profile_host_us']-median_wall))
            area.extend(areas[medoid['replay']])
            for (p,l),d in cts.items():
                lr={**index,'phase':p,'layer':l,'medoid_us':d,'median_us':median(c[p,l] for _,c in grouped)}
                if p=='attention':
                    lr['bracket_median_us']=median(w['layers'][l]['attention_us'] for w in bs)
                layer_rows.append(lr)
            shifts=100*(median_wall/median(nums)-1)
            summaries.append({**medoid,'profile_host_median_us':median_wall,'fresh_plain_mean_us':mean(nums),
                'fresh_plain_median_us':median(nums),'release_host_mean_us':key['release_host_us'],
                'fresh_release_difference_pct':100*(mean(nums)/key['release_host_us']-1),
                'native_binary_sha256':key['binary_sha256'],'score_sha256':key['score_sha256'],'candidate_scores':key['score_count'],
                'producer_math_cap':key['arm'],'job':key['job'],'node':key['nodes'],'gpu':key['gpu'],
                'native_nsight_median_layer_us':median(r['median_us'] for r in layer_rows if r['model']==m and r['H']==h and r['phase']=='attention'),
                'bracket_attn_sum_median_us':btime,'bracket_host_median_us':median(w['host_us'] for w in bs),
                'nsight_host_perturbation_pct':shifts,'trace_samples':len(grouped),'plain_samples':len(nums)})
    assert len(summaries)==6
    for name,rows in [('summary.csv',summaries),('layers.csv',layer_rows),('medoid-phases.csv',area),('replay-nodes.csv',replay_rows),('per-replay-layers.csv',per_layer),
                      ('kernels.csv.gz',nodes_table),('host-calls.csv.gz',hostcalls),('plain-replays.csv',plain),('brackets.csv.gz',bracket_rows),('hardware.csv',hardware),
                      ('symbols.csv',[dict(symbol_id=i,symbol=s) for s,i in symbol_ids.items()])]:
        save(out/name,rows)
    print(f"Verified {len(summaries)} configurations, {len(plain)} plain samples, {len(replay_rows)} Nsight windows and {len(nodes_table)} graph nodes")

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    export(a.raw,a.out)
