"""High-load full-recompute benchmark with completion-driven and independent B=1 clients."""
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import socket
from statistics import median
import subprocess
import sys
import tarfile
import time

import numpy as np
from foreground_study import attach, release, stress
from recompute_campaign import CASES, configure
from serving_campaign import ROOT, atomic_json
from util_pilot import preflight, server

PASS = os.environ.get('HSTU_HIGH_LOAD_PASS', 'base')
REFINE = PASS == 'refine'
FOUR_LANES = PASS == 'lanes'
SUFFIX = '' if PASS == 'base' else '_'+PASS
OUT = ROOT / ('data_high_load'+SUFFIX)
PRIOR = ROOT / 'data_foreground_v2'
REPEATS = (61403, 61613, 61843, 62039, 62273)


def case_plan(model, length):
    previous = json.loads((PRIOR / f'{model}-{length}' / 'plan.json').read_text())
    times = previous['compute_ms']
    mode = min(times, key=lambda name: times[name]['1'])
    times = times[mode]
    cap = min(8, max(map(int, times)))
    solo = 1000 / times['1']
    ceiling = max(int(b) * 1000 / ms for b, ms in times.items() if int(b) <= cap)
    # Use one fixed set of absolute rates for all repeats of each case.
    profiles = []
    for clients in (1, 2, 3, 4, 6, 8, 12, 16):
        profiles.append(dict(name=f'refill-{clients}', sender='refill', clients=clients, cap=cap, dual=False))
    for clients, batch in [(2, 1), (4, 2)]:
        profiles.append(dict(name=f'pipeline-{clients}', sender='refill', clients=clients, cap=batch, dual=False))
        profiles.append(dict(name=f'dual-{clients}', sender='refill', clients=clients, cap=batch, dual=True))
    for name, rate in [('solo80', .80 * solo), ('solo90', .90 * solo), ('solo96', .96 * solo),
                       ('solo100', solo), ('solo105', 1.05 * solo), ('cap90', .90 * ceiling),
                       ('cap98', .98 * ceiling), ('cap110', 1.10 * ceiling)]:
        profiles.append(dict(name='paced-'+name, sender='paced', rate=rate, cap=cap, dual=False))
    profiles.append(dict(name='random-2x', sender='random', rate=2.0 * ceiling, cap=cap, dual=False))
    if REFINE:
        profiles = [dict(name=f'anticipate-{round(lead*100)}', sender='anticipate', clients=2,
                         cap=1, dual=False, lead=lead) for lead in (.04, .12, .30)]
        for clients, batch in ((4, 2), (8, 4), (16, 8)):
            profiles.append(dict(name=f'parallel-{clients}', sender='refill', clients=clients,
                                 cap=min(cap,batch), dual=True))
    if FOUR_LANES:
        cap=min(2,cap)
        profiles=[dict(name=f'fourlane-{clients}-b{batch}', sender='refill', clients=clients, cap=batch, dual=True)
                  for clients,batch in ((4,1),(8,1),(8,cap),(16,cap))]
        # Calibrate this independent clock from earlier sustained one-client measurements.
        # The schedule remains fixed throughout each new run, even if the server falls behind.
        base_folder=ROOT/'data_high_load'/f'{model}-{length}'
        sustained=median(json.loads((base_folder/f'refill-1-{seed}.json').read_text())['achieved'] for seed in REPEATS)
        for fraction in (.60,.73,.90,.97,.99):
            profiles.append(dict(name=f'sustained-pace-{round(100*fraction)}',sender='paced',
                                 rate=sustained*fraction,cap=1,dual=False))
        tight_cases={('S',32768),('M',16384),('M',32768),('L',4096),('L',8192),('L',16384),('L',32768)}
        if (model,length) in tight_cases:
            for lead in (.005,.012,.025):
                profiles.append(dict(name=f'microlead-{round(1000*lead)}',sender='anticipate',clients=2,
                                     cap=1,dual=False,lead=lead))
    return dict(model=model, tokens=length, mode=mode, cap=cap, solo=solo, ceiling=ceiling,
                duration=max(6., 160 / solo), warmup=max(1., 10 / solo), profiles=profiles)


def profile_path(plan, spec, seed):
    return OUT / f"{plan['model']}-{plan['tokens']}" / f"{spec['name']}-{seed}.json"


def assignments(workers):
    saved = {f for m, l in CASES for f in (OUT / f'{m}-{l}').glob('*.json')}
    units = []
    for model, length in CASES:
        plan = case_plan(model, length)
        for seed in REPEATS:
            missing = [s for s in plan['profiles'] if profile_path(plan, s, seed) not in saved]
            if missing:
                weight = sum(plan['duration'] * (2.1 if s['name']=='random-2x' else 1.05) + plan['warmup'] for s in missing)
                units.append((weight, model, length, seed))
    groups = [[] for _ in range(workers)]
    loads = [0.] * workers
    for weight, model, length, seed in sorted(units, reverse=True):
        i = min(range(workers), key=loads.__getitem__)
        groups[i].append([model, length, seed])
        loads[i] += weight
    return groups


def run_one(srv, disp, plan, spec, seed):
    from hstu_poc.load_senders import AnticipatoryRefill, ImmediateRefill, Paced
    arrival = spec['sender']
    rate = spec.get('rate', 0.)
    clients = spec.get('clients', 0)
    initial_period = srv.compute_ms[1] / 1000
    if arrival == 'anticipate':
        source = AnticipatoryRefill(initial_period, spec['lead'])
    elif arrival == 'refill':
        source = ImmediateRefill(clients)
    elif arrival == 'paced':
        source = Paced(rate)
    else:
        source = None
    srv.dispatcher = disp if spec['dual'] else None
    srv.depth = 4 if spec['name'].startswith('fourlane-') else 2
    srv.lead = float('inf')
    duration, warm = plan['duration'], plan['warmup']
    r = srv.run(rate, duration, warmup_s=warm, seed=seed, max_inflight=16, batch_limit=spec['cap'],
                fixed_window=True, sender=source)
    times = np.r_[r['warm_arrival_s'],r['arrival_s']]
    latency = np.r_[r['warm_latency_ms'],1000 * r['lat']]
    lanes = np.r_[r['warm_stream_id'],r['request_stream']]
    order = np.argsort(times, kind='stable')
    times, latency, lanes = times[order], latency[order], lanes[order]
    measured = times >= warm
    assert r['completed']==r['sent']==len(times) and measured.sum()>=50
    errors = int(r['output_errors']+r['err_requests'])
    target = profile_path(plan, spec, seed)
    temp = target.with_suffix('.writing')
    with temp.open('wb') as fp:
        np.savez_compressed(fp, arrival_s=times, latency_ms=latency, stream=lanes)
    temp.replace(target.with_suffix('.npz'))
    result = dict(model=plan['model'],tokens=plan['tokens'],mode=plan['mode'],profile=spec['name'],seed=seed,
                  sender=arrival,clients=clients,offered=rate if rate else None,batch_cap=spec['cap'],
                  dual=spec['dual'],initial_period=initial_period,lead_fraction=spec.get('lead'),
                  secondary_cap=disp.secondary_cap,batch_depth=srv.depth,duration=duration,warmup=warm,n=int(measured.sum()),errors=errors,
                  **{k:r[k] for k in ('gpu_uuid','node','job','sent','completed','achieved','batch_hist','mean_batch',
                                      'live_request_seconds','window_begin_us','window_end_us','peak_active','clock_offset_change_us')})
    atomic_json(target, result)


def worker(lane, groups):
    import torch
    configure(lane)
    rank = 8*int(os.environ['SLURM_PROCID']) + lane
    by_case = defaultdict(list)
    for model, length, seed in groups[rank]:
        by_case[model,length].append(seed)
    deadline = int(os.environ.get('SLURM_JOB_END_TIME', str(round(time.time()+22*60))))-65
    with torch.inference_mode():
        for (model, length), seeds in by_case.items():
            if time.time()+20 >= deadline: break
            plan = case_plan(model, length)
            (OUT/f'{model}-{length}').mkdir(exist_ok=True)
            srv = server(model, length, plan['cap'], plan['mode'])
            if preflight(srv): raise RuntimeError(f'full-forward mismatch {model}-{length}')
            disp = attach(srv, model, length, plan['mode'], secondary_batch=2 if REFINE or FOUR_LANES else 1)
            if FOUR_LANES:
                from hstu_poc.foreground_lanes import ForegroundLanes
                auxiliaries=[disp]
                for _ in range(2):
                    reserved=[d.streams[1].cuda_stream for d in auxiliaries]
                    auxiliaries.append(attach(srv,model,length,plan['mode'],secondary_batch=plan['cap'],reserved_streams=reserved))
                disp=ForegroundLanes(srv,auxiliaries)
                del auxiliaries
                srv.depth=len(disp.servers)
                for s in disp.servers:s.output_errors.zero_()
                torch.cuda.synchronize()
                for iteration in range(16):
                    events=[disp.submit(lane,s.buckets[(iteration+lane)%len(s.buckets)],(iteration//2+lane)%2)
                            for lane,s in enumerate(disp.servers)]
                    for event in events:event.synchronize()
                if any(int(s.output_errors.item()) for s in disp.servers):
                    raise RuntimeError(f'four foreground lanes failed full reference: {model}-{length}')
            if REFINE:
                for primary_size in srv.buckets:
                    for secondary_size in disp.servers[1].buckets:
                        for first in (0,1):
                            a = disp.submit(0, primary_size, first)
                            b = disp.submit(1, secondary_size, 1-first)
                            a.synchronize(); b.synchronize()
                if any(int(lane_server.output_errors.item()) for lane_server in disp.servers):
                    raise RuntimeError(f'mixed batch failed full reference: {model}-{length}')
            if not FOUR_LANES and any(stress(disp)): raise RuntimeError(f'concurrent capture mismatch {model}-{length}')
            for seed in seeds:
                specs=plan['profiles'].copy()
                random.Random(seed + length).shuffle(specs)
                for spec in specs:
                    if profile_path(plan,spec,seed).exists(): continue
                    cost=plan['duration']*(2.6 if spec['name']=='random-2x' else 1.45)+plan['warmup']+3
                    if time.time()+cost < deadline: run_one(srv,disp,plan,spec,seed)
            release(srv,disp)
            del srv,disp
            print('finished assigned time',model,length,seeds,flush=True)


def main():
    job=os.environ['SLURM_JOB_ID']
    node=socket.gethostname().split('.')[0]
    archive=ROOT/('high_load'+SUFFIX+'_observations.tar.gz')
    if len(sys.argv)==1:
        if archive.exists():return
        if FOUR_LANES and not (ROOT/'high_load_observations.tar.gz').exists():return
        if int(os.environ.get('SLURM_JOB_END_TIME',round(time.time()+120)))-time.time()<90:return
    tele=OUT/'telemetry'
    tele.mkdir(parents=True,exist_ok=True)
    assignment=tele/f'{job}-assignment.json'
    if len(sys.argv)==2:
        worker(int(sys.argv[1]),json.loads(assignment.read_text()))
        return
    if os.environ['SLURM_PROCID']=='0':
        atomic_json(assignment,assignments(8*int(os.environ['SLURM_NNODES'])))
    while not assignment.exists():time.sleep(.1)
    ident=f'{job}-{node}'
    log=tele/(ident+'.csv')
    stop=tele/(ident+'.stop')
    mon=subprocess.Popen([sys.executable,str(Path(__file__).with_name('gpu_busy.py')),str(log),str(stop)])
    children=[]
    try:
        time.sleep(2)
        if mon.poll() is not None or not log.exists(): raise RuntimeError('GPU telemetry startup failed')
        for lane in range(8):
            with (ROOT/'logs'/f'highload-{ident}-{lane}.log').open('a') as fp:
                children.append(subprocess.Popen([sys.executable,'-u',__file__,str(lane)],stdout=fp,stderr=subprocess.STDOUT))
        if any([child.wait() for child in children]):raise RuntimeError('serving benchmark worker failed')
    finally:
        time.sleep(2)
        stop.touch()
        if mon.wait():raise RuntimeError('GPU telemetry failed')
    (tele/(ident+'.done')).touch()
    if os.environ['SLURM_PROCID']=='0':
        while len(list(tele.glob(job+'-*.done')))<int(os.environ['SLURM_NNODES']):time.sleep(1)
        if not any(assignments(1)):
            temp=archive.with_suffix('.writing')
            with tarfile.open(temp,'w:gz',compresslevel=1) as ar:ar.add(OUT,arcname='data_high_load')
            temp.replace(archive)
            print('FULL SWEEP COMPLETE',flush=True)

if __name__=='__main__':main()
