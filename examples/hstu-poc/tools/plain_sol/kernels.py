"""Flatten Nsight graph-node traces into one row per kernel ordinal, and aggregate by operation."""
import argparse
from bisect import bisect_right
from collections import Counter,defaultdict
import csv
import gzip
from pathlib import Path
import sqlite3
import statistics as st

def write(path,rows):
    if not rows:return
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def kind(symbol):
    name=symbol.lower()
    if 'compute_attn' in name or 'attention_kernel' in name:return 'HSTU attention'
    if any(x in name for x in ('gemm','nvjet_','cutlass','xmma','s168','sm90_x')):return 'GEMM'
    if 'norm' in name:return 'LayerNorm'
    if any(x in name for x in ('gather','index','scatter','select')):return 'gather / scatter'
    if 'seq_inc' in name:return 'sequence increment'
    if 'elementwise' in name or 'copy_kernel' in name:return 'elementwise / copy'
    return 'other kernel'

def one(path):
    conn=sqlite3.connect(f'file:{path}?mode=ro&immutable=1',uri=True)
    spans=conn.execute("select start,end,text,globalTid from NVTX_EVENTS where text like 'SOL|%' order by start").fetchall()
    if not spans:raise ValueError(path)
    starts=[a[0] for a in spans]
    ids=dict(conn.execute('select id,value from StringIds'))
    tables={r[0] for r in conn.execute("select name from sqlite_master where type='table'")}
    def bucket(t):
        i=bisect_right(starts,t)-1
        return i if i>=0 and t<spans[i][1] else None
    gpu=defaultdict(list);api=defaultdict(list)
    for row in conn.execute('select start,end,shortName,demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,streamId,graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL'):
        a,z,s,d,*launch=row;i=bucket(a)
        if i is None:continue
        assert z<=spans[i][1] and launch[-1] is not None
        gpu[i].append((a,z,ids[s],ids[d],launch[:6],launch[6]))
    for tbl,n in [('CUPTI_ACTIVITY_KIND_MEMCPY','CUDA memcpy'),('CUPTI_ACTIVITY_KIND_MEMSET','CUDA memset')]:
        if tbl in tables:
            for a,z,stream in conn.execute(f'select start,end,streamId from {tbl}'):
                i=bucket(a)
                if i is not None:gpu[i].append((a,z,n,n,[0]*6,stream))
    for tbl in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
        if tbl not in tables:continue
        for a,z,n,tid in conn.execute(f'select start,end,nameId,globalTid from {tbl}'):
            i=bucket(a)
            if i is not None and tid==spans[i][3]:
                api[i].append((a,z,ids[n]))
    bycase=defaultdict(list)
    for i,(a,z,text,_) in enumerate(spans):
        _,c,b,l,m,rep=text.split('|')
        if int(rep)>0:  # exclude the first instrumented replay of every graph
            bycase[c,int(b),int(l),m].append((a,z,sorted(gpu[i]),sorted(api[i])))
    conn.close()
    return bycase

def main(paths,out):
    out.mkdir(exist_ok=True,parents=True)
    nodes=[];rows=[];apis=[];apiseq=[];api_trials=[];ops=[];symbols={}
    for p in paths:
        for (c,b,l,m),samples in one(p).items():
            key=dict(model=c,B=b,L=l,mode=m)
            assert len(samples)==3
            lengths={len(g) for a,z,g,calls in samples};assert len(lengths)==1 and min(lengths)>10
            srow=[];runtime=defaultdict(list)
            for a,z,g,calls in samples:
                sums=Counter();sizes=Counter();end=g[0][0];idle=0;over=0
                for t0,t1,s,d,launch,stream in g:
                    cat=kind(s) if not s.startswith('CUDA ') else s
                    sums[cat]+=(t1-t0)/1000;sizes[cat]+=1
                    idle+=max(0,t0-end)/1000;over+=max(0,min(t1,end)-t0)/1000;end=max(end,t1)
                t=dict(profile_host_us=(z-a)/1000,first_node_us=(g[0][0]-a)/1000,
                       graph_span_us=(end-g[0][0])/1000,last_node_to_host_us=(z-end)/1000,gaps_us=idle,
                       simultaneous_node_us=over,node_count=len(g))
                last_attn=max(node[1] for node in g if kind(node[2])=='HSTU attention')
                t['gpu_after_last_attention_us']=(end-last_attn)/1000
                t['active_gpu_after_last_attention_us']=sum(node[1]-node[0] for node in g if node[0]>=last_attn)/1000
                for cat in sums:t[cat+'_us']=sums[cat];t[cat+'_count']=sizes[cat]
                assert abs(sum(sums.values())+idle-over-t['graph_span_us'])<.01
                srow.append(t)
                grouped=defaultdict(list)
                for t0,t1,name in calls:grouped[name].append((t1-t0)/1000)
                for name,vals in grouped.items():runtime[name].append((len(vals),sum(vals)))
            for name,v in sorted(runtime.items()):
                apis.append(dict(**key,name=name,mean_calls=sum(x for x,y in v)/len(samples),mean_cpu_us=sum(y for x,y in v)/len(samples)))
            rows.append(dict(**key,**{k:st.mean(r.get(k,0) for r in srow) for k in srow[0]}))
            api_names=[tuple(v[2] for v in trial[3]) for trial in samples]
            for rep,(t0,_,_,calls) in enumerate(samples,1):
                for j,(u,v,name) in enumerate(calls,1):
                    api_trials.append(dict(**key,replay=rep,ordinal=j,name=name,start_us=(u-t0)/1000,duration_us=(v-u)/1000))
            common=Counter(api_names).most_common(1)[0][0]
            aligned=[trial for trial,seq in zip(samples,api_names) if seq==common]
            for j,name in enumerate(common):
                apiseq.append(dict(**key,ordinal=j+1,name=name,matching_replays=len(aligned),
                    start_us=st.mean((trial[3][j][0]-trial[0])/1000 for trial in aligned),
                    duration_us=st.mean((trial[3][j][1]-trial[3][j][0])/1000 for trial in aligned)))
            base=samples[0][2]
            nlayer={'S':3,'M':8,'L':8}[c]
            ai=[j for j,v in enumerate(base) if kind(v[2])=='HSTU attention']
            gi=[j for j,v in enumerate(base) if kind(v[2])=='GEMM']
            roles={j:('attention',i) for i,j in enumerate(ai)}
            if len(gi)==2*nlayer+3 and len(ai)==nlayer and all(gi[1+i*2]<ai[i]<gi[2+i*2] for i in range(nlayer)):
                roles[gi[0]]=('embedding GEMM',-1)
                for i in range(nlayer):
                    roles[gi[1+2*i]]=('UVQK GEMM',i);roles[gi[2+2*i]]=('output GEMM',i)
                roles[gi[-2]]=('head GEMM 1',-1);roles[gi[-1]]=('head GEMM 2',-1)
            for j in range(min(lengths)):
                values=[g[j] for _,_,g,_ in samples]
                d=values[0][3]
                assert {v[3] for v in values}=={d}
                tag=symbols.setdefault(d,len(symbols)+1)
                a0=st.mean((v[0]-r[0])/1000 for v,r in zip(values,samples))
                duration=st.mean((v[1]-v[0])/1000 for v in values)
                short=values[0][2]
                op,layer=roles.get(j,('',None))
                if op: ops.append(dict(**key,layer=layer,operation=op,ordinal=j+1,start_us=a0,duration_us=duration))
                nodes.append(dict(**key,ordinal=j+1,operation=op,layer=layer,category=kind(short) if not short.startswith('CUDA ') else short,
                            symbol_id=tag,start_us=a0,duration_us=duration,grid='x'.join(map(str,values[0][4][:3])),
                            block='x'.join(map(str,values[0][4][3:]))))
    write(out/'kernels.csv.gz',nodes);write(out/'kernel_groups.csv',rows);write(out/'cuda_host_calls.csv',apis)
    write(out/'matched_kernel_ops.csv',ops);write(out/'cuda_host_timeline.csv',apiseq)
    write(out/'cuda_host_samples.csv.gz',api_trials)
    write(out/'symbols.csv',[dict(symbol_id=i,demangled=n) for n,i in symbols.items()])
    print(len(rows),'shape/arm pairs,',len(nodes),'kernel ordinals,',len(apis),'API groups')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('profiles',type=Path,nargs='+')
    a=ap.parse_args();main(a.profiles,a.out)
