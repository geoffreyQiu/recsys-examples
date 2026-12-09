"""Repeat-supported, open-loop full-history recompute study on exclusive H100 GPUs."""
import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time

from serving_campaign import ROOT, atomic_json, trial

DATA=ROOT/'data_recompute'
CASES=[(m,l) for l in (32768,16384,8192,4096,2048,1024) for m in 'LMS']
FRACTIONS=(.01,.0225,.035,.0675,.1,.1375,.175,.2125,.25,.29,.33,.37,.41,.45,
           .49,.53,.57,.61,.65,.70,.75,.8,.84,.88,.90,.925,.95,.975,1.,1.03,1.08)
SEEDS=(33013,33179,33457,33809,34039)
ANCHORS=(9001,9128,9255,9382,9509)
REGIONS=(.1,.45,.80,.95,1.03)
HW_CORES=(49,51,53,55,105,107,109,111)
SLOTS=16

def cell(m,l):
    return DATA/f'{m}-{l}'

def configure(lane):
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_device(lane)
    os.sched_setaffinity(0,{HW_CORES[lane]})
    torch.manual_seed(1234)

def open_server(m,l,maxcap,calibrating=False):
    import torch
    from hstu_poc.model import CONFIGS,HSTU
    from hstu_poc.serving2 import RecomputeServer
    cfg=CONFIGS[m]
    # Conservative scratch limit prior to graph capture; a CUDA capture OOM can invalidate a context.
    viable=[b for b in (1,2,4,8,16) if b<=maxcap and b*(l+256)*cfg.hidden*2*40<48*2**30]
    srv=RecomputeServer(HSTU(cfg),cfg,l,256,max_batch=max(viable),depth=2,slo_ms=2000 if calibrating else float('inf'),verify_outputs=True)
    for B,graph in srv.ex.items():
        srv.output_errors.zero_()
        for start in (1,0):
            graph.first.fill_(start)
            graph.graph.replay()
        if srv.output_errors.item():
            raise RuntimeError(f'eager vs replay mismatch during preflight {m} {l} B={B}')
    return srv

def sample_size(f):
    if f==.01:return 120,8.
    if f==.035:return 220,8.
    return (400 if f<.1 else 800),8.

def screen(m,l):
    import torch
    folder=cell(m,l)
    folder.mkdir(exist_ok=True)
    path=folder/'plan.json'
    if path.exists():return
    srv=open_server(m,l,SLOTS,calibrating=True)
    probe=folder/'screen'
    probe.mkdir(exist_ok=True)
    cal=folder/'calibration.json'
    if not cal.exists():
        atomic_json(cal,dict(base=srv.ceiling,buckets=srv.buckets,compute_ms=srv.compute_ms,**srv.measurement))
    info=json.loads(cal.read_text())
    base=info['base']
    policies=sorted({(x,min(x,srv.buckets[-1])) for x in (1,2,4,8,16)} | {(16,1),(16,min(4,srv.buckets[-1]))})
    picks={}
    for f in REGIONS:
        rs=[trial(srv,probe,'screen',f,x,b,27139,base,min_requests=24,min_seconds=2.) for x,b in policies]
        valid=[r for r in rs if not r['errors'] and (r['x']==1 or r['bmax']>1 or srv.buckets==[1])]
        if not valid:raise RuntimeError(f'No correct policy for {m}-{l} at {f}')
        order=sorted(valid,key=lambda r:(not r['stable'],max(0.,.97-r['achieved']/r['offered']),r['p99']))
        picks[f]=list(dict.fromkeys((r['x'],r['bmax']) for r in order))[:2]
    plan=[]
    for f in FRACTIONS:
        near=min(REGIONS,key=lambda y:abs(y-f))
        options=picks[near][:1]
        # Confirm alternatives at high load and at the midpoint between screening regions.
        if f in (.25,.65,.80,.90,.95,1.,1.03):options=picks[near]
        min_n,min_s=sample_size(f)
        for i,(x,b) in enumerate(options):
            seeds=SEEDS+ANCHORS if i==0 and f in (.25,.80) else SEEDS
            plan.append(dict(frac=f,x=x,b=b,seeds=seeds,min_requests=min_n,min_seconds=min_s))
    atomic_json(path,dict(model=m,tokens=l,base=base,points=plan))
    print('CALIBRATED',m,l,'req/s',round(base,2),'buckets',srv.buckets,flush=True)
    srv.close()
    del srv
    gc.collect()
    torch.cuda.empty_cache()

def assignments(nworkers):
    tasks=[]
    for m,l in CASES:
        case=json.loads((cell(m,l)/'plan.json').read_text())
        for point in case['points']:
            f=point['frac']
            q=f*case['base']
            cost=max(point['min_seconds'],point['min_requests']/q)+max(.6,min(2.,12/q))
            for seed in point['seeds']:
                fname=f"confirm-f{f:.5f}-x{point['x']}-b{point['b']}-s{seed}.json"
                tasks.append((cost,m,l,point,seed,fname))
    # Fixed assignment on restart, independent of which workers have already written trials.
    loads=[0.]*nworkers
    lanes=[[] for _ in loads]
    for task in sorted(tasks,key=lambda k:-k[0]):
        w=min(range(nworkers),key=loads.__getitem__)
        loads[w]+=task[0]
        lanes[w].append(task[1:])
    return lanes,loads

def confirm(rank,nworkers):
    import torch
    lanes,loads=assignments(nworkers)
    groups=defaultdict(list)
    for m,l,point,seed,fname in lanes[rank]:
        if not (cell(m,l)/'confirm'/fname).exists():groups[m,l].append((point,seed))
    print('SCHEDULE expected measured minutes',round(loads[rank]/60,1), 'groups',len(groups),flush=True)
    for (m,l),unit in sorted(groups.items(),key=lambda a:CASES.index(a[0])):
        base=json.loads((cell(m,l)/'calibration.json').read_text())['base']
        out=cell(m,l)/'confirm'
        out.mkdir(exist_ok=True)
        srv=open_server(m,l,max(pt['b'] for pt,seed in unit))
        random.Random(7128+rank+l).shuffle(unit)
        for pt,seed in unit:
            if pt['b'] not in srv.buckets:raise RuntimeError(f'unavailable captured batch cap {pt}')
            trial(srv,out,'confirm',pt['frac'],pt['x'],pt['b'],seed,base,
                  min_requests=pt['min_requests'],min_seconds=pt['min_seconds'])
        print('FINISHED',m,l,len(unit),'trials',flush=True)
        srv.close()
        del srv
        gc.collect()
        torch.cuda.empty_cache()

def launch(stage):
    node=int(os.environ['SLURM_PROCID'])
    hostname=socket.gethostname().split('.')[0]
    ident=f"{os.environ['SLURM_JOB_ID']}-{hostname}-{stage}"
    directory=DATA/'telemetry'
    directory.mkdir(parents=True,exist_ok=True)
    stop=directory/f'{ident}.stop'
    path=directory/f'{ident}.csv'
    monitor=None
    if stage=='confirm':
        monitor=subprocess.Popen([sys.executable,str(Path(__file__).with_name('gpu_busy.py')),str(path),str(stop)])
        time.sleep(2)
        if monitor.poll() is not None or not path.exists() or path.stat().st_size<100:
            raise RuntimeError('GPU telemetry failed preflight')
    procs=[]
    try:
        for lane in range(8):
            log=ROOT/'logs'/f'{ident}-gpu{lane}.log'
            with log.open('a') as stream:
                procs.append(subprocess.Popen([sys.executable,'-u',__file__,stage,'--lane',str(lane)],stdout=stream,stderr=subprocess.STDOUT))
        failures=[]
        for i,p in enumerate(procs):
            if p.wait():failures.append(i)
        if failures:raise RuntimeError(f'workers failed on {hostname} {stage}: {failures}')
    finally:
        if monitor:
            time.sleep(2)
            stop.touch()
            if monitor.wait():raise RuntimeError('GPU telemetry collection failed')

    if stage=='confirm':
        # Package the request timings on the compute nodes once telemetry has drained.
        import tarfile
        (directory/f'{ident}.done').touch()
        if node==0:
            expected=int(os.environ['SLURM_NNODES'])
            pattern=f"{os.environ['SLURM_JOB_ID']}-*-confirm.done"
            while len(list(directory.glob(pattern)))<expected:time.sleep(5)
            dest=ROOT/'recompute_observations.tar.gz'
            tmp=dest.with_suffix('.tmp')
            with tarfile.open(tmp,'w:gz',compresslevel=1) as ar:
                ar.add(DATA,arcname='data_recompute')
                for src in (Path(__file__),Path(__file__).with_name('gpu_busy.py'),ROOT/'hstu_poc/serving2.py',
                            ROOT/'bench/serving_campaign.py',ROOT/'scripts/recompute_study.sbatch'):
                    ar.add(src,arcname='reproduction/'+src.name)
            tmp.replace(dest)
            print('PACKAGED',dest,flush=True)

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('stage',choices=['screen','confirm'])
    arg.add_argument('--lane',type=int)
    a=arg.parse_args()
    if a.lane is None:launch(a.stage)
    else:
        import torch
        rank=int(os.environ['SLURM_PROCID'])*8+a.lane
        nworkers=int(os.environ['SLURM_NNODES'])*8
        configure(a.lane)
        with torch.inference_mode():
            if a.stage=='screen':
                for m,l in CASES[rank::nworkers]:screen(m,l)
            else:confirm(rank,nworkers)
