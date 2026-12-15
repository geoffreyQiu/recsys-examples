"""Export every native request/host API/graph node and a single additive medoid per shape."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sqlite3
from statistics import mean, median


def save(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path,"wt",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def read_db(path):
    db=sqlite3.connect(f"file:{path}?mode=ro&immutable=1",uri=True)
    tab={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    sym=dict(db.execute("select id,value from StringIds"))
    windows=db.execute("select start,end,text,globalTid from NVTX_EVENTS where text like 'REQ|%' order by start").fetchall()
    if not windows:
        raise ValueError(f"No annotated requests in {path}")
    left=[x[0] for x in windows]
    def bucket(t):
        i=bisect_right(left,t)-1
        return i if i>=0 and t<windows[i][1] else None
    groups=defaultdict(list)
    apis=defaultdict(list)
    annotations=defaultdict(list)
    for a,z,short,full,stream,node,*launch in db.execute(
        "select start,end,shortName,demangledName,streamId,graphNodeId,gridX,gridY,gridZ,blockX,blockY,blockZ from CUPTI_ACTIVITY_KIND_KERNEL"):
        i=bucket(a)
        if i is not None:
            if not node or z>windows[i][1]:raise ValueError("Graph kernel outside request")
            groups[i].append((a,z,sym[short],sym[full],stream,node,*launch))
    for table,name in (("CUPTI_ACTIVITY_KIND_MEMCPY","CUDA memcpy"),("CUPTI_ACTIVITY_KIND_MEMSET","CUDA memset")):
        if table not in tab:continue
        for a,z,stream,node in db.execute(f"select start,end,streamId,graphNodeId from {table}"):
            i=bucket(a)
            if i is not None:groups[i].append((a,z,name,name,stream,node,*([0]*6)))
    for table,kind in (("CUPTI_ACTIVITY_KIND_DRIVER","driver"),("CUPTI_ACTIVITY_KIND_RUNTIME","runtime")):
        if table not in tab:continue
        for a,z,n,tid in db.execute(f"select start,end,nameId,globalTid from {table}"):
            i=bucket(a)
            if i is not None and tid==windows[i][3]:apis[i].append((a,z,sym[n],kind))
    for a,z,name,tid in db.execute("select start,end,text,globalTid from NVTX_EVENTS where text in ('POST_FIRST','GRAPH_REPLAY','POST_REST')"):
        i=bucket(a)
        if i is not None and tid==windows[i][3]:annotations[i].append((a,z,name,'host section'))
    db.close()
    for i,(a,z,label,_) in enumerate(windows):
        _,model,h,arm,seq=label.split('|')
        if len(annotations[i])!=3:raise ValueError("Missing host call markers")
        yield (model,int(h),arm,int(seq)),(a,z,sorted(groups[i]),sorted(annotations[i]+apis[i]))


def assign(model,gpu):
    symbols=[k[3].lower() for k in gpu]
    count={"S":3,"M":8}[model]
    att=[i for i,s in enumerate(symbols) if "compute_attn" in s or "attention_kernel" in s]
    gem=[i for i,s in enumerate(symbols) if i not in att and any(t in s for t in ("gemm","nvjet_","s168","xmma","sm90_x"))]
    if len(gem)!=2*count+3 or len(att)!=count:
        raise ValueError(f"{model} attention={att} GEMMs={gem}. Inspect symbols {[(i,x[:115]) for i,x in enumerate(symbols)]}")
    phases=[None]*len(symbols)
    def mark(fr,to,phase,layer):
        for i in range(fr,to):
            if phases[i]:raise ValueError((i,phases[i]))
            phases[i]=(phase,layer)
    # The first command is the device sequence increment used by every graph replay.
    assert "seq_inc" in symbols[0]
    mark(0,1,"graph_setup",-1)
    pre=[gem[1+2*l]-1 for l in range(count)]
    assert all("norm" in symbols[i] for i in pre)
    mark(1,pre[0],"embedding",-1)
    last_gather=next(i for i in range(gem[2*count]+1,gem[-2]) if "gather" in symbols[i] or "index" in symbols[i])
    for l in range(count):
        p=pre[l]
        a=att[l]
        scatter=[i for i in range(p,a) if "index_copy" in symbols[i]]
        if len(scatter)!=2 or scatter[1]!=scatter[0]+1:
            raise ValueError(("scatter mismatch",symbols[p:a]))
        mark(p,scatter[0],"pre_attention_projection",l)
        mark(scatter[0],scatter[1]+1,"scatter",l)
        mark(scatter[1]+1,a,"graph_setup",l)
        mark(a,a+1,"attention",l)
        mark(a+1,pre[l+1] if l+1<count else last_gather,"post_attention_projection",l)
    mark(last_gather,last_gather+1,"gather",-1)
    mark(last_gather+1,len(symbols),"head",-1)
    assert all(phases)
    return phases


def read_jsonl(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def export(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    plain=defaultdict(list)
    release={}
    for model in "SM":
        for row in read_jsonl(raw/f"{model}-plain.replays.jsonl"):
            plain[model,row["H"],row["arm"]].append(row)
        for row in read_jsonl(raw/f"{model}-plain.jsonl"):
            release[model,row["H"]]=row
    brackets=defaultdict(list)
    bracket_host=defaultdict(list)
    for model in "SM":
        for r in read_jsonl(raw/f"{model}-events.attnevents.jsonl"):
            brackets[model,r["H"],r["arm"],r["replay"]].append(r)
        for r in read_jsonl(raw/f"{model}-events.replays.jsonl"):
            bracket_host[model,r["H"],r["arm"]].append(r)
    traced={}
    for model in "SM":
        for key,span in read_db(raw/f"{model}-nodes.sqlite"):traced[key]=span
    hardware=[]
    for m in "SM":
        probe=release[m,512]
        db=sqlite3.connect(f"file:{raw}/{m}-nodes.sqlite?mode=ro&immutable=1",uri=True)
        db.row_factory=sqlite3.Row
        info=[dict(r) for r in db.execute("select name,uuid,id,smCount,clockRate,memoryBandwidth,totalMemory,l2CacheSize,computeMajor,computeMinor from TARGET_INFO_GPU where uuid=?", (probe["gpu"],))]
        if len(info)!=1:raise ValueError(("GPU mapping mismatch",probe["gpu"]))
        props=info[0]
        hardware.append(dict(model=m,job=probe["job"],nodes=probe["nodes"],gpu_name=props["name"],gpu_uuid=props["uuid"],
            cuda_device_id=props["id"],sm_count=props["smCount"],device_property_clock_rate_hz=props["clockRate"],
            device_property_peak_hbm_bytes_s=props["memoryBandwidth"],l2_bytes=props["l2CacheSize"],
            total_gpu_bytes=props["totalMemory"],compute_capability=f"{props['computeMajor']}.{props['computeMinor']}"))
        db.close()
    save(out/"hardware.csv",hardware)
    op_rows=[];api_rows=[];all_metrics=[];by_case=defaultdict(list);symbol_id={}
    PHASES=("graph_setup","embedding","pre_attention_projection","scatter","attention","post_attention_projection","gather","head")
    for (m,h,arm,replay),(begin,end,gpu,calls) in sorted(traced.items()):
        key=dict(model=m,B=1,H=h,C=1024,arm=arm,replay=replay)
        phases=assign(m,gpu)
        rows=[]
        dur=(end-begin)/1000
        def interval(phase,layer,lo,hi):
            return dict(**key,phase=phase,layer=layer,start_us=(lo-begin)/1000,end_us=(hi-begin)/1000,duration_us=(hi-lo)/1000)
        rows.append(interval("host_before_gpu",-1,begin,gpu[0][0]))
        active=Counter()
        prev=gpu[0][0]
        for j,((a,z,short,full,stream,node,*launch),(phase,l)) in enumerate(zip(gpu,phases),1):
            if a<prev: raise ValueError(f"Parallel graph nodes have overlapping times in {key}, merge busy spans before adding")
            if prev<a:rows.append(interval("graph_gaps",l,prev,a))
            sid=symbol_id.setdefault(full,len(symbol_id)+1)
            info=dict(ordinal=j,symbol_id=sid,short=short,stream=stream,node=node,grid='x'.join(map(str,launch[:3])),block='x'.join(map(str,launch[3:])))
            row=interval(phase,l,a,z);rows.append(row);op_rows.append({**row,**info})
            active[phase,l]+=(z-a)/1000
            prev=z
        rows.append(interval("host_after_gpu",-1,prev,end))
        for i,(a,z,name,kind) in enumerate(calls,1):
            api_rows.append(dict(**key,ordinal=i,name=name,kind=kind,start_us=(a-begin)/1000,end_us=(z-begin)/1000,duration_us=(z-a)/1000))
        sums=Counter()
        for r in rows:sums[r["phase"]]+=r["duration_us"]
        assert abs(sum(sums.values())-dur)<0.001
        rt=dict(**key,profile_host_us=dur,**{p+"_us":sums[p] for p in (*PHASES,"host_before_gpu","graph_gaps","host_after_gpu")},
             gpu_active_us=sum(active.values()),graph_span_us=(prev-gpu[0][0])/1000)
        all_metrics.append(rt)
        if replay>0:by_case[m,h,arm].append((rt,rows,active))
    summary=[];layers=[];medoid_rows=[];paired=[]
    for (m,h,arm),items in sorted(by_case.items()):
        assert len(items)==7
        data=plain[m,h,arm]
        assert len(data)==48
        center=median(v[0]["profile_host_us"] for v in items)
        rt,rows,active=min(items,key=lambda v:abs(v[0]["profile_host_us"]-center))
        medoid_rows.extend(rows)
        br=release[m,h]
        result={**rt,"host_plain_median_us":median(v["host_us"] for v in data),"host_plain_mean_us":mean(v["host_us"] for v in data),
             "event_plain_median_us":median(v["event_us"] for v in data),"profile_host_median_us":center,
             "stock_plain_mean_us":1000*br["host_mean_ms"],"stock_plain_median_us":1000*median(br["host_samples_ms"]),
             "stock_score_sha256":br["score_sha256"],"route":br["producer"],"job":br["job"],"nodes":br["nodes"],
             "samples_plain_per_arm":len(data),"samples_trace_per_arm":len(items)}
        for field in ("record_pre_us","replay_call_us","post_us","record_wait_us"):
            result["plain_median_"+field]=median(v[field] for v in data)
        sparse=bracket_host[m,h,arm]
        assert len(sparse)==48
        median_e=median(r["host_us"] for r in sparse)
        sr=min(sparse,key=lambda r:abs(r["host_us"]-median_e))
        def times(replay):
            b=brackets[m,h,arm,replay]
            assert len(b)=={"S":3,"M":8}[m]
            return sum(r["attention_us"] for r in b)
        result.update(sparse_host_median_us=median_e,sparse_event_median_us=median(r["event_us"] for r in sparse),
            sparse_attn_sum_median_us=median(times(r["replay"]) for r in sparse),
            sparse_medoid_replay=sr["replay"],sparse_medoid_host_us=sr["host_us"],
            sparse_medoid_attn_us=times(sr["replay"]),sparse_medoid_other_us=sr["host_us"]-times(sr["replay"]))
        summary.append(result)
        idx=dict(model=m,B=1,H=h,C=1024,arm=arm)
        for phase,l in sorted(active):
            layers.append(dict(**idx,layer=l,phase=phase,medoid_us=active[phase,l],median_us=median(v[2][phase,l] for v in items)))
    for m,h,arm in sorted(plain):
        if arm!="physical":continue
        ps={r["replay"]:r for r in plain[m,h,arm]}
        ready=plain[m,h,"all-ready"]
        delta=lambda field:[ps[r["replay"]][field]-r[field] for r in ready]
        paired.append(dict(model=m,B=1,H=h,C=1024,pairs=len(ps),physical_minus_ready_paired_median_host_us=median(delta("host_us")),physical_minus_ready_paired_mean_host_us=mean(delta("host_us")),physical_minus_ready_paired_median_event_us=median(delta("event_us"))))
    save(out/"summary.csv",summary)
    save(out/"layers.csv",layers)
    save(out/"phases.csv",medoid_rows)
    save(out/"paired.csv",paired)
    save(out/"sparse-events.csv.gz",[r for group in brackets.values() for r in group])
    save(out/"sparse-requests.csv",[r for group in bracket_host.values() for r in group])
    save(out/"replay-nodes.csv",all_metrics)
    save(out/"kernels.csv.gz",op_rows)
    save(out/"host-calls.csv.gz",api_rows)
    save(out/"symbols.csv",[dict(symbol_id=i,demangled=name) for name,i in symbol_id.items()])
    save(out/"plain-replay.csv",[v for vs in plain.values() for v in vs])
    model_path=out.parent/"model/cases.csv"
    if model_path.is_file():
        models={(r["model"],int(r["H"])):r for r in csv.DictReader(model_path.open())}
        sidx={(r["model"],r["H"],r["arm"]):r for r in summary}
        decomp=[]
        for m,h in sorted(models):
            published=models[m,h]
            p=sidx[m,h,"physical"]["host_plain_mean_us"]
            r=sidx[m,h,"all-ready"]["host_plain_mean_us"]
            sw=float(published["wire_request_us"]);sr=float(published["ready_request_us"])
            gap=p-sw;compute=r-sr;actual_net=p-r;model_net=sw-sr
            assert abs(gap-compute-actual_net+model_net)<1e-6
            decomp.append(dict(model=m,B=1,H=h,C=1024,physical_mean_us=p,all_ready_mean_us=r,
                wire_sol_us=sw,all_ready_sol_us=sr,physical_gap_us=gap,all_ready_gap_us=compute,
                measured_exposed_fetch_us=actual_net,model_exposed_fetch_us=model_net))
        save(out/"gap-identity.csv",decomp)
    assert len(summary)==12 and len(paired)==6
    print(f"{len(summary)} shape/arm pairs, {len(traced)} traced requests, {len(op_rows)} graph nodes")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    export(a.raw,a.out)
