"""Verified B=1-sender CPU-verbs serving study. Run by scripts/serving_study.sbatch."""
import argparse
import datetime
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"
LOGS = ROOT / "logs"
# One job, one matched NIC/GPU per experiment. Balance long-history, low-rate trials.
CELLS = [
    [('L', 32768)], [('S', 4096), ('M', 32768)],
    [('S', 1024), ('L', 16384)], [('M', 1024), ('S', 32768)],
    [('L', 4096), ('M', 16384)], [('L', 1024), ('M', 8192)],
    [('S', 8192), ('L', 8192)], [('M', 4096), ('S', 16384)],
]
SCREEN = (0.45, 0.88, 1.0)
RATES = (0.45, 0.9, 0.65, 0.25, 0.8, 0.95, 0.98, 1.0, 1.03, 0.1, 0.035, 0.01)
REPEATS = 5


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))
    tmp.replace(path)


def connect(lane):
    import torch
    import torch.distributed as dist
    from p2 import NICS, WORKER_CORES, fill_pool
    from hstu_poc.ext import ext
    rank = int(os.environ['SLURM_PROCID'])
    torch.set_num_threads(1)
    torch.cuda.set_device(lane)
    os.environ['MASTER_PORT'] = str(19500 + (int(os.environ['SLURM_JOB_ID']) % 2000) * 9 + lane)
    dist.init_process_group('gloo', rank=rank, world_size=2, timeout=datetime.timedelta(hours=5))
    E = ext()
    pool = 16 * 2**30
    size = 24 * 2**30 if rank == 0 else pool
    tr = E.VerbsKV(NICS[lane], size, rank == 0, 4, 64, 0, WORKER_CORES[lane] if rank == 0 else -1)
    info = [None, None]
    dist.all_gather_object(info, tr.local_info())
    tr.connect(info[1-rank])
    if rank == 1:
        fill_pool(E, tr.local(), 99)
    else:
        tr.set_spin(True)
        tr.set_inline_post(True)
        # One CPU for the arrival loop, a separate socket-local core for the verbs worker.
        target = WORKER_CORES[lane] + 1
        try:
            os.sched_setaffinity(0, {target})
        except OSError as e:
            print(f'could not pin arrival thread to CPU {target}: {e}',flush=True)
        print(f'GPU {lane}, NIC {NICS[lane]}, arrival CPU mask {sorted(os.sched_getaffinity(0))}, '
              f'requested worker CPU {WORKER_CORES[lane]}',flush=True)
    dist.barrier()
    return rank, E, tr, pool


def check_delayed(srv):
    import torch
    from hstu_poc.kvsource import VerbsKVSource
    srv.output_errors.zero_()
    for B in sorted(set([1, min(2, srv.buckets[-1]), srv.buckets[-1]])):
        ex = srv.ex[B]
        for variant, s0 in ((0, srv.n_slots-B), (1, 0)):
            srv.variant = variant
            for k, v in srv.ring.views:
                for data in (k, v):
                    data[s0*srv.ring.R:(s0+B)*srv.ring.R].zero_()
            torch.cuda.synchronize()
            seq = VerbsKVSource._engine_seq.get(id(srv.tr), 0) + 1
            for i in range(B):
                srv.seqs[s0+i] = seq+i
            # The consumer is launched first. CUDA calls that synchronize the device
            # are forbidden until the delayed CPU producer has posted every transfer.
            ex.launch(s0, s0+B-1)
            time.sleep(0.002)
            if ex.done.query():
                raise RuntimeError(f'graph completed before its KV reads were posted at slot {s0}, B={B}')
            srv._post_range(s0, B)
            torch.cuda.synchronize()
    errors = srv.output_errors.item()
    if errors:
        raise RuntimeError(f'delayed producer or slot reuse failed for {errors} requests')
    srv.variant = 0


def trial(srv, folder, phase, frac, x, bmax, seed, base, *, min_requests=None, min_seconds=None):
    import numpy as np
    path = folder / f'{phase}-f{frac:.5f}-x{x}-b{bmax}-s{seed}.json'
    if path.exists():
        return json.loads(path.read_text())
    q = base * frac
    screen = phase == 'screen'
    dur = max(2., min(10., 80/q)) if screen else max(5., (120 if frac<=.01 else 220)/q)
    if min_requests is not None:
        dur = max(min_seconds, min_requests/q)
    warm = max(0.6, min(2., 12/q))
    t = time.perf_counter()
    res = srv.run(q, dur, warmup_s=warm, seed=seed, slo_ms=100, max_inflight=x,
                  batch_limit=bmax, fixed_window=True)
    if res['peak_active'] > x or max(res['batch_hist']) > bmax:
        raise RuntimeError(f'server exceeded X={x} or batch limit {bmax}')
    a = res.pop('arrival_s')
    lat = res.pop('lat')*1000
    order = np.argsort(a)
    a, lat = a[order],lat[order]
    stream = res.pop('request_stream',None)
    stream_data = {}
    if stream is not None:
        ids = stream[order]
        res['stream_p99_ms'] = {str(k):float(np.percentile(lat[ids==k],99)) for k in np.unique(ids)}
        res['stream_counts'] = {str(k):int((ids==k).sum()) for k in np.unique(ids)}
        stream_data['stream_id'] = ids
        wa,wl,ws = (res.pop(k) for k in ('warm_arrival_s','warm_latency_ms','warm_stream_id'))
        whole_lat=np.r_[wl,lat];whole_ids=np.r_[ws,ids]
        res['all_p99_ms']=float(np.percentile(whole_lat,99))
        res['all_stream_p99_ms']={str(k):float(np.percentile(whole_lat[whole_ids==k],99)) for k in np.unique(whole_ids)}
        stream_data.update(warm_arrival_s=wa.astype('f4'),warm_latency_ms=wl.astype('f4'),warm_stream_id=ws)
    h = max(1, len(lat)//2)
    p99 = float(np.percentile(lat, 99))
    p1 = float(np.percentile(lat[:h], 99))
    p2 = float(np.percentile(lat[h:], 99)) if len(lat)>1 else p1
    # Substantial tail growth over the run is evidence of an accumulating queue.
    drift_limit = max(2*1000/base, dur*1000*0.01)
    errors = int(res['output_errors']) + int(res['err_requests'])
    r = dict(phase=phase, frac=frac, offered=q, x=x, bmax=bmax, seed=seed, duration=dur,
             warmup=warm, n=len(lat), p99=p99, p99_first=p1, p99_last=p2,
             max_ms=float(np.max(lat)), p50=float(np.median(lat)), stable=bool(
                 res['achieved'] >= 0.97*q and p2-p1 <= drift_limit and res['sent']==res['completed']),
             errors=errors, drift_limit_ms=drift_limit, elapsed=time.perf_counter()-t, **res)
    if not screen:
        np.savez_compressed(path.with_suffix('.npz'), arrival_s=a.astype('f4'), latency_ms=lat.astype('f4'), **stream_data)
    if getattr(srv,'burst_guard_fallback',False):
        r['burst_guard_fallback']=True
    atomic_json(path,r)
    return r


def study_cell(cfgname,L,lane,E,tr,pool,smoke):
    import torch
    from hstu_poc.model import HSTU, CONFIGS
    from hstu_poc.serving2 import FetchServer
    cfg=CONFIGS[cfgname]
    folder=DATA / (os.environ.get('HPOC_SMOKE_NAME',f'smoke-{os.environ["SLURM_JOB_ID"]}') if smoke else f'{cfgname}-{L}')
    folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists(): return
    nslots=min(16, pool//(cfg.layers*2*L*cfg.hd*2))
    if smoke: nslots=4
    model=HSTU(cfg)
    base=None
    for mode in ('t4s','fused'):
        marker=folder/f'{mode}-complete.json'
        if marker.exists(): continue
        out=folder/mode
        out.mkdir(exist_ok=True)
        # Keep the number of captured batch sizes modest for high-history reference generation.
        maxb=min(nslots,8)
        srv=FetchServer(model,cfg,L,256,'verbs',tr,E,tr.local(),pool,n_slots=nslots,max_batch=maxb,
                        check_every=0,verify_outputs=True,p4=mode)
        print('capture',cfgname,L,mode,srv.compute_ms,flush=True)
        srv.build_references()
        check_delayed(srv)
        print('reference and delayed producer PASS',cfgname,L,mode,flush=True)
        base_path=folder/'base.json'
        if base_path.exists(): base=json.loads(base_path.read_text())['base']
        else:
            base=srv.ceiling
            atomic_json(base_path,dict(base=base,nic_ceiling=srv.nic_ceiling,gpu_ceiling=srv.gpu_ceiling,
                                       gpu=lane,job=os.environ['SLURM_JOB_ID'],slots=srv.n_slots))
        if smoke:
            for x,b in ((1,1),(2,2),(4,4)):
                r=trial(srv,out,'screen',.5,x,b,117,base)
                if r['errors'] or r['peak_active']>x: raise RuntimeError(str(r))
            print('SMOKE PASSED',flush=True)
        else:
            if mode=='t4s':
                xs=[x for x in (1,2,4,8,16) if x<=srv.n_slots]
                policies=[(x,b) for x in xs for b in sorted({1,min(x,maxb)})]
                screens=[trial(srv,out,'screen',f,x,b,1109,base)
                         for f in SCREEN for x,b in policies]
                if any(r['errors'] for r in screens): print('SCREEN ERRORS: see raw observations',flush=True)
                # Select an auto-batching candidate per load region on a disjoint seed;
                # a cap of one is the fallback at light load. Keep X=1 as an independent control.
                for f in RATES:
                    region=min(SCREEN,key=lambda sf:abs(sf-f))
                    candidates=[r for r in screens if r['frac']==region and r['errors']==0
                                and r['bmax']==min(r['x'],maxb)]
                    if not candidates: raise RuntimeError('all screening policies failed correctness')
                    def score(r):
                        return (not r['stable'], max(0.,.97-r['achieved']/r['offered']), r['p99'])
                    selected=sorted(candidates,key=score)[:1 if f<=.01 else 2]
                    best=selected[0]
                    finalists={(r['x'],r['bmax']) for r in selected}
                    if f in (.45,.9,.98):
                        finalists.add((1,1))
                        finalists.add((best['x'],1))
                    atomic_json(out/f'policy-{f:.5f}.json',dict(x=best['x'],bmax=best['bmax']))
                    for x,b in sorted(finalists):
                        for i in range(REPEATS):
                            trial(srv,out,'confirm',f,x,b,9001+127*i,base)
                    print('confirmed',cfgname,L,f,'auto',best['x'],best['bmax'],flush=True)
            else:
                # Paired tuned whole-layer control at the same absolute rates and NIC.
                for f in RATES:
                    chosen=json.loads((folder/'t4s'/f'policy-{f:.5f}.json').read_text())
                    for i in range(REPEATS):
                        trial(srv,out,'control',f,chosen['x'],chosen['bmax'],9001+127*i,base)
        srv.close()
        del srv
        gc.collect()
        torch.cuda.empty_cache()
        atomic_json(marker,dict(passed=True))
    atomic_json(folder/'complete.json',dict(complete=True))


def worker(lane,smoke):
    import torch
    import torch.distributed as dist
    rank,E,tr,pool=connect(lane)
    if rank==0:
        with torch.inference_mode():
            torch.manual_seed(1234)
            for cfg,L in ([('M',1024)] if smoke else CELLS[lane]):
                study_cell(cfg,L,lane,E,tr,pool,smoke)
    dist.barrier()
    tr.destroy()
    dist.destroy_process_group()


def launch(lane,smoke):
    rank=os.environ['SLURM_PROCID']
    job=os.environ['SLURM_JOB_ID']
    log=LOGS/f'{job}-{"smoke" if smoke else "sweep"}-gpu{lane}-r{rank}.log'
    with log.open('a',buffering=1) as f:
        args=[sys.executable,'-u',__file__,'--lane',str(lane)]
        if smoke: args.append('--smoke')
        return subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--lane',type=int)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.lane is not None:
        worker(args.lane,args.smoke)
    else:
        LOGS.mkdir(exist_ok=True)
        DATA.mkdir(exist_ok=True)
        if launch(0,True).wait(): raise SystemExit('smoke failed; see logs/')
        print('paired smoke passed',flush=True)
        pool=[launch(i,False) for i in range(len(CELLS))]
        failed=[i for i,p in enumerate(pool) if p.wait()]
        if failed: raise SystemExit(f'failed lanes {failed}; see logs/')
        if os.environ['SLURM_PROCID']=='0':
            os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'build'/'mpl'))
            subprocess.run([sys.executable,str(ROOT/'bench'/'analyze_serving.py'),
                            str(DATA),str(ROOT/'report'),'--plot'],check=True)
            subprocess.run([sys.executable,str(ROOT/'bench'/'report_serving.py'),
                            str(DATA),str(ROOT/'report')],check=True)
        print('CAMPAIGN COMPLETE',flush=True)
