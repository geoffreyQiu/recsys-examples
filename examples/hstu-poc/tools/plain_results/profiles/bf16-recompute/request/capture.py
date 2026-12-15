"""Timers on the original full-recompute graph, validated against every published native hash and score."""
import argparse
import csv
import functools
import inspect
import json
import os
from pathlib import Path
import sys
import time

import torch
from registers import recompute

REF=Path(os.environ["PROJECT"])/"results/fp8_followup_c1024/recompute-selected.csv"
STATE={}
ORIGINAL=recompute.grid.run_cell


def record(graph,h,phase,model,layer_events):
    if phase=="plain":
        return
    first=torch.cuda.Event(enable_timing=True)
    last=torch.cuda.Event(enable_timing=True)
    first.record();last.record();last.synchronize()
    key=f"REQ|{model}|{h}|recompute"
    for _ in range(16):
        graph.replay();last.record();last.synchronize()
    for trial in range(12 if phase=="nodes" else 48):
        if phase=="nodes":
            torch.cuda.nvtx.range_push(f"{key}|{trial}")
        t0=time.perf_counter_ns()
        first.record()
        graph.replay()
        last.record()
        while not last.query():
            pass
        dur=time.perf_counter_ns()-t0
        if phase=="nodes":
            torch.cuda.nvtx.range_pop()
        report=dict(replay=trial,host_us=dur/1000,event_us=first.elapsed_time(last)*1000)
        if phase=="brackets":
            report["layers"]=[dict(layer=i,start_us=first.elapsed_time(b)*1000,end_us=first.elapsed_time(z)*1000,
                                  attention_us=b.elapsed_time(z)*1000) for i,(b,z) in enumerate(layer_events)]
        STATE["windows"].append(report)


def wrapped(model,cfg,mode,hist,cand,args,extra_sources):
    layer_events=[]
    native=model.attention
    if STATE["phase"]=="brackets":
        layer_events=[(torch.cuda.Event(enable_timing=True,external=True),torch.cuda.Event(enable_timing=True,external=True)) for _ in range(cfg.layers)]
        @functools.wraps(native)
        def bracketed(q,k,v,cuq,cuk,mq,mk,targets,layer=None):
            if not torch.cuda.is_current_stream_capturing():
                return native(q,k,v,cuq,cuk,mq,mk,targets,layer)
            begin,end=layer_events[layer]
            begin.record()
            result=native(q,k,v,cuq,cuk,mq,mk,targets,layer)
            end.record()
            return result
        model.attention=bracketed
    src=inspect.getsource(ORIGINAL)
    anchor='    res["score_count"] = scores.numel()'
    assert src.count(anchor)==1
    ns=dict(ORIGINAL.__globals__)
    ns["extension"]=lambda g:record(g,hist[0],STATE["phase"],cfg.name,layer_events)
    code=src.replace(anchor,anchor+'\n    extension(g)')
    exec(compile(code,"<release graph capture with extra untimed replays>","exec"),ns)
    try:
        return ns["run_cell"](model,cfg,mode,hist,cand,args,extra_sources)
    finally:
        model.attention=native


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("model");p.add_argument("phase");p.add_argument("out",type=Path);a=p.parse_args()
    cases={int(r['H']):r for r in csv.DictReader(REF.open()) if r['model']==a.model and r['B']=='1' and int(r['H']) in (512,1024,2048)}
    assert len(cases)==3
    STATE['phase']=a.phase
    recompute.grid.run_cell=wrapped
    mm=recompute.MeasuredModel(a.model)
    if a.phase=='nodes':
        torch.cuda.cudart().cudaProfilerStart()
    props=torch.cuda.get_device_properties(0)
    with a.out.open('w') as fout:
        for h,release in cases.items():
            arm=(int(release['producer_cap']),int(release['consumer_cap']))
            for block in range(3 if a.phase=='plain' else 1):
                STATE['windows']=[]
                r=mm.run(1,h,arm,48 if a.phase=='plain' else 12)
                if r['binary_sha256']!=release['binary_sha256'] or r['score_sha256']!=release['score_sha256']:
                    raise RuntimeError(f"Hash or full-output mismatch: {a.model}, {h}, {r}, {release}")
                r.update(model=a.model,B=1,H=h,C=1024,workflow='recompute',phase=a.phase,block=block,windows=STATE['windows'],
                    job=os.environ['SLURM_JOB_ID'],nodes=os.environ['SLURM_JOB_NODELIST'],gpu=str(props.uuid),SM=props.multi_processor_count,
                    gpu_name=props.name,control_release_job=release['job'],release_host_us=1000*float(release['host_mean_ms']))
                print(json.dumps(r,separators=(',',':')),file=fout,flush=True)
                print(a.phase,a.model,h,block,r['gpu_mean_ms'],flush=True)
    if a.phase=='nodes':torch.cuda.cudart().cudaProfilerStop()


if __name__=='__main__':main()
