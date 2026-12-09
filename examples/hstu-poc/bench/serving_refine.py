"""Bisect wide load intervals for selected p99 budgets using paired two-node trials."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import defaultdict

from serving_campaign import CELLS, DATA, LOGS, REPEATS, ROOT, SCREEN, atomic_json, check_delayed, connect, trial

BUDGETS = (10, 100, 1000)
ROUNDS = 2
MAX_RATIO = 1.15


def decide(folder):
    runs = defaultdict(list)
    for f in folder.glob('*-f*.json'):
        r = json.loads(f.read_text())
        if r['phase'] in ('confirm', 'refine') and (r['bmax'] > 1 or r['x'] == 1):
            runs[r['frac'], r['x'], r['bmax']].append(r)
    rates = sorted({f for (f,x,b),rs in runs.items() if len(rs) == REPEATS})
    proposals = {}
    for target in BUDGETS:
        supported = []
        for (f,x,b),rs in runs.items():
            if len(rs) != REPEATS: continue
            valid = [r['achieved'] for r in rs if r['stable'] and r['errors']==0 and r['p99']<=target]
            if len(valid) >= 3:
                supported.append((f,sorted(valid,reverse=True)[2],x,b))
        if not supported: continue
        lo,_,x,b = max(supported)
        hi = next((f for f in rates if f>lo),None)
        if hi is None or hi/lo <= MAX_RATIO: continue
        mid = round((lo*hi)**.5,5)
        candidate = proposals.setdefault(mid, dict(frac=mid,lo=lo,hi=hi,targets=[],incumbents=[]))
        candidate['targets'].append(target)
        if [x,b] not in candidate['incumbents']:
            candidate['incumbents'].append([x,b])
    return list(proposals.values())


def policies(out, item, maxb):
    region = min(SCREEN, key=lambda f:abs(f-item['frac']))
    screen = [json.loads(p.read_text()) for p in out.glob(f'screen-f{region:.5f}-*.json')]
    auto = [r for r in screen if not r['errors'] and r['bmax']==min(r['x'],maxb)]
    ranking = sorted(auto, key=lambda r:(not r['stable'],max(0.,.97-r['achieved']/r['offered']),r['p99']))
    best = (ranking[0]['x'],ranking[0]['bmax'])
    # Preserve an already successful policy for the tighter bracket and the
    # screened choice for this load. Test a second policy when they coincide.
    candidates = [best,*(tuple(p) for p in item['incumbents']),*((r['x'],r['bmax']) for r in ranking)]
    return best, list(dict.fromkeys(candidates))[:2]


def cap_tests(out):
    # Revisit the cap where the server actually filled batches of eight with
    # sixteen available slots. Requiring this in three seeds avoids a single burst.
    hits = defaultdict(list)
    for f in out.glob('confirm-*-x16-b8-*.json'):
        r = json.loads(f.read_text())
        if r['frac']>=.8:
            hits[r['frac']].append(r['errors']==0 and r['batch_hist'].get('8',0)>=.01*r['batches'])
    return sorted(frac for frac,rs in hits.items() if len(rs)==REPEATS and sum(rs)>=3)


def cell(cfgname, length, lane, E, tr, pool):
    import torch
    from hstu_poc.model import HSTU, CONFIGS
    from hstu_poc.serving2 import FetchServer

    folder = DATA/f'{cfgname}-{length}'
    marker = folder/'refinement-complete.json'
    if marker.exists(): return
    if not (folder/'complete.json').exists():
        raise RuntimeError(f'primary campaign is incomplete: {folder.name}')
    base_info = json.loads((folder/'base.json').read_text())
    if base_info['gpu'] != lane:
        raise RuntimeError('refinement must use the same GPU/NIC index as the original run')
    base, nslots = base_info['base'], base_info['slots']
    maxb = min(8,nslots)
    out = folder/'t4s'
    first = folder/'refinement-round0.json'
    if not first.exists(): atomic_json(first,decide(out))
    extra_caps = cap_tests(out)
    if not json.loads(first.read_text()) and not extra_caps:
        atomic_json(marker,dict(rates=[],cap_test_rates=[],budgets=BUDGETS))
        return

    cfg = CONFIGS[cfgname]
    model = HSTU(cfg)
    chosen = {}
    for mode in ('t4s','fused'):
        srv = FetchServer(model,cfg,length,256,'verbs',tr,E,tr.local(),pool,n_slots=nslots,
                          max_batch=16 if extra_caps else maxb,check_every=0,verify_outputs=True,p4=mode)
        srv.build_references()
        check_delayed(srv)
        print('reference and delayed producer PASS',cfgname,length,mode,flush=True)
        if mode=='t4s':
            for iteration in range(ROUNDS):
                path = folder/f'refinement-round{iteration}.json'
                if not path.exists(): atomic_json(path,decide(out))
                for item in json.loads(path.read_text()):
                    f = item['frac']
                    best, finalists = policies(out,item,maxb)
                    chosen[f] = best
                    for x,b in finalists:
                        for i in range(REPEATS):
                            trial(srv,out,'refine',f,x,b,9001+127*i,base)
                    print('refined',folder.name,'target ms',item['targets'],'load fraction',f,flush=True)
        else:
            for f,(x,b) in chosen.items():
                for i in range(REPEATS):
                    trial(srv,folder/'fused','refctrl',f,x,b,9001+127*i,base)
        for f in extra_caps:
            for batch_cap in (4,16):
                phase = 'cap' if mode=='t4s' else 'capctrl'
                for i in range(REPEATS):
                    trial(srv,folder/mode,phase,f,16,batch_cap,9001+127*i,base)
        srv.close()
        del srv
        gc.collect()
        torch.cuda.empty_cache()
    atomic_json(marker,dict(rates=sorted(chosen),cap_test_rates=extra_caps,budgets=BUDGETS,job=os.environ['SLURM_JOB_ID']))


def worker(lane):
    import torch
    import torch.distributed as dist
    rank,E,tr,pool = connect(lane)
    if rank==0:
        with torch.inference_mode():
            torch.manual_seed(1234)
            for cfg,length in CELLS[lane]:
                cell(cfg,length,lane,E,tr,pool)
    dist.barrier()
    tr.destroy()
    dist.destroy_process_group()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--lane',type=int)
    args=ap.parse_args()
    if args.lane is not None:
        worker(args.lane)
    else:
        ps=[]
        rank=os.environ['SLURM_PROCID']
        for lane in range(len(CELLS)):
            log=LOGS/f'{os.environ["SLURM_JOB_ID"]}-refine-gpu{lane}-r{rank}.log'
            with log.open('a',buffering=1) as f:
                ps.append(subprocess.Popen([sys.executable,'-u',__file__,'--lane',str(lane)],
                                           stdout=f,stderr=subprocess.STDOUT))
        failed=[lane for lane,p in enumerate(ps) if p.wait()]
        if failed: raise SystemExit(f'failed refinement lanes {failed}')
        if rank=='0':
            os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'build'/'mpl'))
            for name,extra in [('analyze_serving.py',['--plot']),('report_serving.py',[])]:
                subprocess.run([sys.executable,str(ROOT/'bench'/name),str(DATA),str(ROOT/'report'),*extra],check=True)
        print('REFINEMENT COMPLETE',flush=True)
