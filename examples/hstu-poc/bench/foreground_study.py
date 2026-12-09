"""Select and confirm all-foreground serving policies on the same H100 and arrival seeds."""
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import tarfile
import time
from statistics import median

from serving_campaign import ROOT, atomic_json, trial
from recompute_campaign import CASES, FRACTIONS, sample_size, configure
from util_pilot import BASE, OUT as PILOTS, server, preflight

OUT=ROOT/'data_foreground_v2'
SEEDS=(51043,51203,51407,51613,51803)
ANCHORS=(52009,52147,52313,52501,52711)
PAIRED=(.01,.035,.1,.25,.45,.65,.8,.90,.98,1.03)
REGIONS=(.10,.45,.80,.95)
CONFIRM_LANES=48

def attach(main,m,l,mode,secondary_batch=1,reserved_streams=()):
    from hstu_poc.serving2 import RecomputeServer
    from hstu_poc.recompute_dispatch import BurstDispatch
    import torch
    primary_capture=torch.cuda.graph.default_capture_stream
    # Stream objects come from a finite CUDA stream pool. Reused handles share library scratch.
    reserved={primary_capture.cuda_stream,torch.cuda.current_stream().cuda_stream,*reserved_streams}
    for _ in range(32):
        secondary_stream=torch.cuda.Stream()
        if secondary_stream.cuda_stream not in reserved:break
    else:
        raise RuntimeError('dedicated capture stream unavailable')
    alt=RecomputeServer(main.model,main.cfg,l,256,max_batch=secondary_batch,depth=2,slo_ms=2000,verify_outputs=True,
                        readout=None if mode=='stock' else mode,capture_stream=secondary_stream)
    if preflight(alt):raise RuntimeError('secondary stream failed stock per-request reference')
    return BurstDispatch(main,alt,secondary_stream)

def stress(dispatcher):
    import torch
    main,other=dispatcher.servers
    # Exercise both streams simultaneously; an isolated replay cannot detect shared library scratch.
    for srv in (main,other):srv.output_errors.zero_()
    torch.cuda.synchronize()
    for i in range(24):
        b=main.buckets[i % len(main.buckets)] if i%4==0 else 1
        a=dispatcher.submit(0,b,i%2)
        bdone=dispatcher.submit(1,1,(i//2)%2)
        a.synchronize();bdone.synchronize()
    return [int(srv.output_errors.item()) for srv in (main,other)]

def release(srv,dispatcher):
    import torch
    if dispatcher:
        for secondary in dispatcher.servers[1:]:
            secondary.close()
    srv.dispatcher=None
    srv.close()
    gc.collect()
    torch.cuda.empty_cache()

def score(r):
    # Apply the same budget to the aggregate and each stream.
    return max(r['p99'],r['all_p99_ms'],*r['stream_p99_ms'].values(),*r['all_stream_p99_ms'].values())

def tune(m,l):
    case=f'{m}-{l}'
    dest=OUT/case
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'plan.json').exists():return
    pilot=json.loads((PILOTS/case/'pilot.json').read_text())
    old=json.loads((BASE/case/'plan.json').read_text())
    cal=json.loads((BASE/case/'calibration.json').read_text())
    base=old['base']
    cap=min(8,max(cal['buckets']))
    eligible=[k for k,v in pilot.items() if k!='stock' and v['errors']==0 and all(r['errors']==0 for r in v['trials'])]
    def ranking(k):
        z=pilot[k]
        service_ratio=z['service1_ms']/pilot['stock']['service1_ms']
        comp=[a['p99']/max(b['p99'],.01) for a,b in zip(z['trials'],pilot['stock']['trials']) if a['stable'] and b['stable']]
        return .6*math.log(service_ratio)+.4*math.log(median(comp) if comp else service_ratio)
    modes=['stock',*sorted(eligible,key=ranking)]
    screened=defaultdict(list); sm={}
    accepted=[]
    for mode in modes:
        if len(accepted)>=2:break
        srv=server(m,l,cap,mode)
        if preflight(srv):
            release(srv,None)
            print('Discarded capture mismatch',case,mode,flush=True)
            continue
        disp=attach(srv,m,l,mode)
        stress_errors=stress(disp)
        print('dual-stream stress',case,mode,stress_errors,flush=True)
        atomic_json(dest/f'{mode}-stress.json',dict(errors=stress_errors))
        burst_ok=not any(stress_errors)
        accepted.append(mode)
        sm[mode]=dict(srv.compute_ms)
        for f in REGIONS:
            near=min(old['points'],key=lambda p:abs(p['frac']-f))
            x,b=near['x'],min(cap,near['b'])
            specs=list(dict.fromkeys([('lead',x,b),('eager',x,b),('eager',max(4,x),min(4,cap)),
                                      ('burst',max(4,x),b),('burst',max(4,x),min(4,cap))]))
            for sched,x,b in specs:
                if sched=='burst' and not burst_ok:continue
                srv.lead=.0005 if sched=='lead' else float('inf')
                srv.dispatcher=disp if sched=='burst' else None
                d=dest/'screen'/mode/sched
                d.mkdir(parents=True,exist_ok=True)
                rr=[trial(srv,d,'screen',f,x,b,seed,base,min_requests=30,min_seconds=2.)
                    for seed in (57107,57331)]
                if any(r['errors'] for r in rr):
                    if sched=='burst':burst_ok=False
                    continue
                # A stable run is preferred; max across streams prevents hiding a slow secondary lane.
                k=(sum(not r['stable'] for r in rr),max(max(0.,.97-r['achieved']/r['offered']) for r in rr),
                   median(score(r) for r in rr))
                screened[f].append((k,dict(mode=mode,scheduler=sched,x=x,b=b)))
        if not burst_ok:
            for f in REGIONS:
                screened[f]=[(k,s) for k,s in screened[f] if (s['mode'],s['scheduler'])!=(mode,'burst')]
        release(srv,disp)
        del srv,disp
    if 'stock' not in accepted:raise RuntimeError('stock failed')
    def pick(f,stock):
        group=screened[min(REGIONS,key=lambda r:abs(f-r))]
        if stock: group=[(k,s) for k,s in group if s['mode']=='stock' and s['scheduler']=='lead']
        return min(group,key=lambda z:z[0])[1]
    speed=max(1.,max(sm['stock'][1]/g[1] for g in sm.values()))
    fractions=list(FRACTIONS)
    while fractions[-1]<min(1.7,1.06*speed):
        fractions.append(round(fractions[-1]+.05,4))
    points=[]
    for f in fractions:
        n,seconds=sample_size(f)
        seeds=SEEDS+ANCHORS if f in (.25,.8) else SEEDS
        points.append(dict(frac=f,min_requests=n,min_seconds=seconds,seeds=seeds,
                           opt=pick(f,False),control=pick(f,True) if f in PAIRED else None))
    atomic_json(dest/'plan.json',dict(base=base,cap=cap,points=points,compute_ms=sm,
                                      screening={str(k):v for k,v in screened.items()}))
    print('tuned',case,'modes',accepted,'load points',len(points),flush=True)

def assignments(nworkers):
    tasks=[]
    for m,l in CASES:
        case=json.loads((OUT/f'{m}-{l}'/'plan.json').read_text())
        for p in case['points']:
            q=p['frac']*case['base']
            cost=(max(p['min_seconds'],p['min_requests']/q)+max(.6,min(2.,12/q)))*(1+bool(p['control']))
            for seed in p['seeds']:tasks.append((cost,m,l,p,seed))
    loads=[0.]*nworkers
    lanes=[[] for _ in loads]
    for cost,m,l,p,s in sorted(tasks,key=lambda v:-v[0]):
        rank=min(range(nworkers),key=loads.__getitem__)
        loads[rank]+=cost;lanes[rank].append((m,l,p,s))
    return lanes,loads

def result_path(m,l,p,arm,seed):
    spec=p[arm]
    stem=f"confirm-f{p['frac']:.5f}-x{spec['x']}-b{spec['b']}-s{seed}.json"
    return OUT/f'{m}-{l}'/arm/stem

def allocate_workers(workers):
    lanes,_=assignments(CONFIRM_LANES)
    # A committed JSON follows the matching raw timing file. Read each result directory once.
    saved={p for m,l in CASES for arm in ('opt','control') for p in (OUT/f'{m}-{l}'/arm).glob('*.json')}
    bases={c:json.loads((OUT/f'{c[0]}-{c[1]}'/'plan.json').read_text())['base'] for c in CASES}
    unfinished=[]
    for lane,items in enumerate(lanes):
        remaining=0.
        for m,l,p,seed in items:
            arms=[arm for arm in ('opt','control') if p[arm]]
            if all(result_path(m,l,p,arm,seed) in saved for arm in arms):continue
            q=p['frac']*bases[m,l]
            # Cost both sides of an orphaned pair in case it moves to another GPU.
            remaining+=len(arms)*(max(p['min_seconds'],p['min_requests']/q)+max(.6,min(2.,12/q)))
        if remaining:unfinished.append((lane,remaining))
    groups=[[] for _ in range(workers)]
    loads=[0. for _ in groups]
    for lane,remaining in sorted(unfinished,key=lambda item:-item[1]):
        worker=min(range(workers),key=loads.__getitem__)
        if groups[worker] and loads[worker]+remaining>58*60:continue
        groups[worker].append(lane)
        loads[worker]+=remaining
    return groups

def confirm(rank,nworkers):
    import torch
    uid='GPU-'+str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid).removeprefix('GPU-')
    lanes,loads=assignments(nworkers)
    groups=defaultdict(list)
    # Short backfill slots still run whole seeds and both arms of any matched pair.
    # Leave time for graph setup, draining, telemetry and committing the observations.
    end=os.environ.get('SLURM_JOB_END_TIME')
    seconds_left=float(end)-time.time() if end else 23*60
    budget=math.inf if seconds_left>=62*60 else max(0.,.81*(seconds_left-120))
    planned=0.
    models=set()
    bases={c:json.loads((OUT/f'{c[0]}-{c[1]}'/'plan.json').read_text())['base'] for c in CASES}
    for m,l,p,seed in sorted(lanes[rank],key=lambda row:CASES.index(row[:2])):
        arms=[a for a in ('control','opt') if p[a]]
        existing={arm:result_path(m,l,p,arm,seed) for arm in arms if result_path(m,l,p,arm,seed).exists()}
        if len(existing)==len(arms):continue
        q=p['frac']*bases[m,l]
        captures={(m,l,a,p[a]['mode']) for a in arms}
        cost=len(arms)*(max(p['min_seconds'],p['min_requests']/q)+max(.6,min(2.,12/q))+1)
        cost+=8*len(captures-models)
        if planned+cost>budget:continue
        planned+=cost
        models.update(captures)
        for arm,path in existing.items():
            old=json.loads(path.read_text())
            if old['gpu_uuid']==uid:continue
            dest=OUT/'interrupted'/f'{m}-{l}'/arm/old['job']
            dest.mkdir(parents=True,exist_ok=True)
            path.rename(dest/path.name)
            path.with_suffix('.npz').rename(dest/path.with_suffix('.npz').name)
        for arm in arms:
            spec=p[arm]
            if not result_path(m,l,p,arm,seed).exists():
                groups[m,l,arm,spec['mode']].append((p,spec,seed))
    print('logical worker',rank,'planned minutes',round(planned/60,1),'slot remaining minutes',
          round(seconds_left/60,1),flush=True)
    for (m,l,arm,mode),entries in sorted(groups.items(),key=lambda v:(CASES.index(v[0][:2]),
            (v[0][2]=='opt') ^ bool((rank+CASES.index(v[0][:2]))%2),v[0][3])):
        dest=OUT/f'{m}-{l}';base=json.loads((dest/'plan.json').read_text())['base']
        srv=server(m,l,max(spec['b'] for _,spec,_ in entries),mode)
        if preflight(srv):raise RuntimeError(f'confirmation capture mismatch: {m}-{l} {mode}')
        disp=attach(srv,m,l,mode) if any(s['scheduler']=='burst' for _,s,_ in entries) else None
        burst_guard_failed=False
        if disp:
            errors=stress(disp)
            if any(errors):
                burst_guard_failed=True
                print('startup check selected serial execution',m,l,mode,errors,flush=True)
                atomic_json(dest/f"guard-{os.environ['SLURM_JOB_ID']}-{rank}-{mode}.json",dict(errors=errors))
        out=dest/arm;out.mkdir(exist_ok=True)
        random.Random(1089+rank+l).shuffle(entries)
        for p,s,seed in entries:
            srv.lead=.0005 if s['scheduler']=='lead' else float('inf')
            srv.burst_guard_fallback=burst_guard_failed and s['scheduler']=='burst'
            srv.dispatcher=disp if s['scheduler']=='burst' and not burst_guard_failed else None
            trial(srv,out,'confirm',p['frac'],s['x'],s['b'],seed,base,min_requests=p['min_requests'],min_seconds=p['min_seconds'])
        print('done',m,l,arm,mode,len(entries),flush=True)
        release(srv,disp)
        del srv,disp

def main(stage):
    import torch
    if len(sys.argv)==2:
        lane=int(sys.argv[1]);configure(lane)
        rank=int(os.environ['SLURM_PROCID'])*8+lane
        with torch.inference_mode():
            if stage=='tune':
                workers=8*int(os.environ['SLURM_NNODES'])
                for m,l in CASES[rank::workers]:tune(m,l)
            else:
                for logical_lane in json.loads(os.environ['HSTU_CONFIRM_GROUPS'])[rank]:
                    confirm(logical_lane,CONFIRM_LANES)
        return
    job=os.environ['SLURM_JOB_ID'];node=socket.gethostname().split('.')[0]
    tele=OUT/'telemetry';tele.mkdir(parents=True,exist_ok=True)
    ident=f'{job}-{node}-{stage}';stop=tele/(ident+'.stop');mon=None
    if stage=='confirm':
        # Cohorts are paired before partitioning; a stock/tuned pair always stays on one GPU.
        selection=tele/f'{job}-assignment.json'
        if os.environ['SLURM_PROCID']=='0' and not selection.exists():
            groups=allocate_workers(8*int(os.environ['SLURM_NNODES']))
            atomic_json(selection,dict(groups=groups))
        while not selection.exists():time.sleep(.1)
        assignment=json.loads(selection.read_text())
        os.environ['HSTU_CONFIRM_GROUPS']=json.dumps(assignment['groups'])
        print('CONFIRM LANES',assignment['groups'],flush=True)
        log=tele/(ident+'.csv')
        mon=subprocess.Popen([sys.executable,str(Path(__file__).with_name('gpu_busy.py')),str(log),str(stop)])
        time.sleep(2)
        if mon.poll() is not None or not log.exists() or log.stat().st_size<100:raise RuntimeError('NVML preflight failed')
    ps=[]
    try:
        for lane in range(8):
            with (ROOT/'logs'/f'util-{ident}-{lane}.log').open('a') as f:
                ps.append(subprocess.Popen([sys.executable,'-u',sys.argv[0],str(lane)],stdout=f,stderr=subprocess.STDOUT))
        if any([p.wait() for p in ps]):raise RuntimeError('failed foreground serving worker')
    finally:
        if mon:
            time.sleep(2);stop.touch()
            if mon.wait():raise RuntimeError('telemetry failed')
    if stage=='confirm':
        (tele/f'{ident}.done').touch()
        if os.environ['SLURM_PROCID']=='0':
            while len(list(tele.glob(f'{job}-*-confirm.done')))<int(os.environ['SLURM_NNODES']):time.sleep(3)
            if any(allocate_workers(1)):return
            archive=ROOT/'foreground_observations.tar.gz';tmp=archive.with_suffix('.tmp')
            with tarfile.open(tmp,'w:gz',compresslevel=1) as t:
                t.add(OUT,arcname='data_foreground')
                t.add(PILOTS,arcname='pilot')
                if (ROOT/'data_foreground').exists():t.add(ROOT/'data_foreground',arcname='initial_screen')
            tmp.replace(archive)
