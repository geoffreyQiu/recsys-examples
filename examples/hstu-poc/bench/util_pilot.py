"""Compare unmodified scoring, compact readout, and submission policy on matched arrivals."""
from pathlib import Path
import gc
import json
import os
import subprocess
import sys
from statistics import median

from serving_campaign import ROOT, atomic_json, trial
from recompute_campaign import CASES, configure
OUT=ROOT/'data_util_pilot'
BASE=ROOT/'data_recompute'

def server(m,l,cap,mode):
    import torch
    from hstu_poc.model import CONFIGS,HSTU
    from hstu_poc.serving2 import RecomputeServer
    cfg=CONFIGS[m]
    srv=RecomputeServer(HSTU(cfg),cfg,l,256,max_batch=cap,depth=2,slo_ms=2000,
                           verify_outputs=True,readout=None if mode=='stock' else mode)
    srv.trace_dispatch=True
    return srv

def preflight(srv):
    import torch
    srv.output_errors.zero_()
    for b,e in srv.ex.items():
        for first in (0,1):
            e.first.fill_(first);e.graph.replay()
    return int(srv.output_errors.item())

def pilot(m,l):
    import torch
    dest=OUT/f'{m}-{l}'
    dest.mkdir(parents=True,exist_ok=True)
    cal=json.loads((BASE/dest.name/'calibration.json').read_text())
    plan=json.loads((BASE/dest.name/'plan.json').read_text())
    opts={f:next(p for p in plan['points'] if p['frac']==f) for f in (.175,.53,.8)}
    results={}
    modes=['stock','queries','rows','positions']
    for mode in modes:
        cap=min(8,max(p['b'] for p in opts.values()),max(cal['buckets']))
        srv=server(m,l,cap,mode)
        err=preflight(srv)
        # Robust B=1 graph service timing on the probed GPU.
        ts=[]
        for i in range(11):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record();srv.ex[1].graph.replay();b.record();b.synchronize();ts.append(a.elapsed_time(b))
        row=dict(errors=err,service1_ms=median(ts),compute_ms=srv.compute_ms,trials=[])
        if not err:
            for f,pt in opts.items():
                for lead in (.0005, float('inf')):
                    srv.lead=lead
                    d=dest/(mode+('-immediate' if lead>1 else '-default'))
                    d.mkdir(exist_ok=True)
                    r=trial(srv,d,'screen',f,pt['x'],min(pt['b'],cap),16027,cal['base'],min_requests=40,min_seconds=2.0)
                    row['trials'].append(dict(frac=f,eager=lead>1,p99=r['p99'],errors=r['errors'],stable=r['stable'],achieved=r['achieved']))
        results[mode]=row
        if mode=='positions':
            compact=[k for k in ('queries','rows') if results[k]['errors']==0]
            modes.append(min(compact,key=lambda k:results[k]['service1_ms'])+'_pos' if compact else 'scatter_pos')
        print(m,l,mode,err,'service ms',round(row['service1_ms'],3),flush=True)
        srv.close();del srv;gc.collect();torch.cuda.empty_cache()
    atomic_json(dest/'pilot.json',results)

def main():
    if len(sys.argv)==2:
        import torch
        lane=int(sys.argv[1]);configure(lane)
        rank=int(os.environ['SLURM_PROCID'])*8+lane
        with torch.inference_mode():
            for m,l in CASES[rank::(int(os.environ['SLURM_NNODES'])*8)]:
                pilot(m,l)
        return
    host=os.environ['SLURM_PROCID']
    procs=[]
    for i in range(8):
        with (ROOT/'logs'/f"util-{os.environ['SLURM_JOB_ID']}-pilot-{host}-{i}.log").open('a') as f:
            procs.append(subprocess.Popen([sys.executable,'-u',__file__,str(i)],stdout=f,stderr=subprocess.STDOUT))
    if any([p.wait() for p in procs]):raise SystemExit('pilot worker failed')
if __name__=='__main__':main()
