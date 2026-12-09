"""Two-node pre-saturation load sweep and independent repeat checks."""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from serving_campaign import CELLS, DATA, LOGS, ROOT, atomic_json, check_delayed, connect, trial

PLAN_PATH=Path(__file__).with_name('dense_serving_plan.json')
RESULTS=ROOT/'data_dense'
SEEDS=(33013,33179,33457,33809,34039)

def measure_case(model_name, length, lane, E, tr, pool, case):
    import torch
    from hstu_poc.model import HSTU, CONFIGS
    from hstu_poc.serving2 import FetchServer
    name=f'{model_name}-{length}'
    dst=RESULTS/name
    dst.mkdir(parents=True,exist_ok=True)
    done=dst/'complete.json'
    if done.exists():return
    base_info=json.loads((DATA/name/'base.json').read_text())
    if case['lane']!=lane or base_info['gpu']!=lane or abs(case['base']/base_info['base']-1)>1e-8:
        raise ValueError(f'GPU/NIC assignment or calibration changed for {name}')
    points=case['points'].copy()
    random.Random(173+length+lane).shuffle(points)
    # Spread load levels through the campaign; finish the very long sparse probes last.
    points.sort(key=lambda p:p['frac']<.04)
    for phase in ('screen','dense','anchor'):
        (dst/phase).mkdir(exist_ok=True)
    batch_cap=max(b for item in points for x,b in item['policies'])
    cfg=CONFIGS[model_name]
    srv=FetchServer(HSTU(cfg),cfg,length,256,'verbs',tr,E,tr.local(),pool,
                    n_slots=base_info['slots'],max_batch=batch_cap,check_every=0,verify_outputs=True,p4='t4s')
    try:
        srv.build_references()
        check_delayed(srv)
        print('Reference and delayed producer PASS',name,flush=True)
        for item in points:
            f,phase=item['frac'],item['kind']
            policies=item['policies']
            if len(policies)>1:
                screens=[trial(srv,dst/'screen','screen',f,x,b,27139,case['base'],min_requests=36,min_seconds=2)
                         for x,b in policies]
                clean=[r for r in screens if r['errors']==0]
                if not clean:raise RuntimeError(f'All candidate policies failed output checking at {name} {f}')
                winner=min(clean,key=lambda r:(not r['stable'],max(0,.97-r['achieved']/r['offered']),r['p99']))
                x,b=winner['x'],winner['bmax']
            else:
                x,b=policies[0]
            for seed in SEEDS:
                trial(srv,dst/phase,phase,f,x,b,seed,case['base'],
                      min_requests=item['min_requests'],min_seconds=item['min_seconds'])
            print('Five runs complete',name,phase,f,'X',x,'cap',b,flush=True)
        atomic_json(done,dict(job=os.environ['SLURM_JOB_ID'],lane=lane,points=len(points),seeds=SEEDS))
    finally:
        srv.close()
    del srv
    gc.collect()
    torch.cuda.empty_cache()

def worker(lane):
    import torch
    import torch.distributed as dist
    rank,E,tr,pool=connect(lane)
    if rank==0:
        plan=json.loads(PLAN_PATH.read_text())
        with torch.inference_mode():
            torch.manual_seed(1234)
            for m,l in CELLS[lane]:
                measure_case(m,l,lane,E,tr,pool,plan[f'{m}-{l}'])
    dist.barrier()
    tr.destroy()
    dist.destroy_process_group()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--lane',type=int)
    args=parser.parse_args()
    if args.lane is not None:
        worker(args.lane)
        return
    rank=os.environ['SLURM_PROCID']
    processes=[]
    for lane in range(len(CELLS)):
        path=LOGS/f'{os.environ["SLURM_JOB_ID"]}-dense-gpu{lane}-r{rank}.log'
        with path.open('a',buffering=1) as stream:
            processes.append(subprocess.Popen([sys.executable,'-u',__file__,'--lane',str(lane)],
                                              stdout=stream,stderr=subprocess.STDOUT))
    failed=[lane for lane,proc in enumerate(processes) if proc.wait()]
    if failed:raise SystemExit(f'failed lanes {failed}')
    if rank=='0':
        import tarfile
        archive=ROOT/'dense_observations.tar.gz'
        tmp=archive.with_suffix('.tmp')
        with tarfile.open(tmp,'w:gz',compresslevel=1) as out:
            out.add(RESULTS,arcname='data_dense')
            for path in (PLAN_PATH,Path(__file__),Path(__file__).with_name('plan_dense_serving.py'),
                         Path(__file__).with_name('serving_campaign.py'),ROOT/'scripts'/'serving_study.sbatch'):
                out.add(path,arcname='reproduction/'+path.name)
            for log in LOGS.glob('*-dense-gpu*-r0.log'):
                out.add(log,arcname='logs/'+log.name)
        tmp.replace(archive)
    print('DENSE COMPLETE',flush=True)

if __name__=='__main__':
    main()
