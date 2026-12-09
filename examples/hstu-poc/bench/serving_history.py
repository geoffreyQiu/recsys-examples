"""Extend the measured serving curves to one history length on three GPU/NIC pairs."""
import argparse
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

from analyze_serving import confirmation_rows, groups, write_csv
from plan_dense_serving import build
from serving_campaign import DATA, LOGS, ROOT, atomic_json, connect, study_cell
from serving_dense import RESULTS, measure_case
from serving_refine import cell as refine_cell

# Match the GPU/NIC and CPU placement of each model's 1,024-token trial.
LANES = {'S': 2, 'M': 3, 'L': 5}


def worker(model, length, dst):
    import torch
    import torch.distributed as dist

    lane = LANES[model]
    rank, engine, transport, pool = connect(lane)
    if rank == 0:
        with torch.inference_mode():
            torch.manual_seed(1234)
            study_cell(model, length, lane, engine, transport, pool, smoke=False)
            torch.manual_seed(1234)
            refine_cell(model, length, lane, engine, transport, pool)
            previous = dst / f'{model}-confirmation.csv'
            write_csv(previous, confirmation_rows(groups(DATA, (model,), (length,))))
            layout = [()] * lane + [((model, length),)]
            plan = build(previous, layout)
            atomic_json(dst / f'{model}-plan.json', plan)
            torch.manual_seed(1234)
            measure_case(model, length, lane, engine, transport, pool, plan[f'{model}-{length}'])
    dist.barrier()
    transport.destroy()
    dist.destroy_process_group()


def collect(length, dst, job):
    plan = {}
    for model in LANES:
        plan.update(json.loads((dst / f'{model}-plan.json').read_text()))
    atomic_json(dst / 'plan.json', plan)
    write_csv(dst / 'confirmation_runs.csv', confirmation_rows(groups(DATA, LANES, (length,))))
    archive = dst / 'observations.tar.gz'
    tmp = archive.with_suffix('.tmp')
    with tarfile.open(tmp, 'w:gz', compresslevel=1) as tar:
        for case in plan:
            for root in (DATA, RESULTS):
                tar.add(root / case, arcname=f'{root.name}/{case}')
        tar.add(dst / 'plan.json', arcname='reproduction/plan.json')
        for lane in LANES.values():
            log = LOGS / f'{job}-h{length}-gpu{lane}-r0.log'
            tar.add(log, arcname=f'logs/{log.name}')
    tmp.replace(archive)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--length', type=int, required=True)
    parser.add_argument('--model', choices=LANES)
    args = parser.parse_args()
    if args.length <= 0:
        parser.error('history length must be positive')
    dst = ROOT / f'history_{args.length}'
    dst.mkdir(exist_ok=True)
    if args.model:
        worker(args.model, args.length, dst)
        return

    rank = os.environ['SLURM_PROCID']
    job = os.environ['SLURM_JOB_ID']
    processes = {}
    for model, lane in LANES.items():
        log = LOGS / f'{job}-h{args.length}-gpu{lane}-r{rank}.log'
        with log.open('a', buffering=1) as stream:
            processes[model] = subprocess.Popen(
                [sys.executable, '-u', __file__, '--length', str(args.length), '--model', model],
                stdout=stream, stderr=subprocess.STDOUT)
    failed = [model for model, proc in processes.items() if proc.wait()]
    if failed:
        raise SystemExit(f'Failed serving runs for {failed}. See {LOGS}')
    if rank == '0':
        collect(args.length, dst, job)
    print('HISTORY SWEEP COMPLETE', args.length, flush=True)


if __name__ == '__main__':
    main()
