"""Run the reference plain-run workload with matched shape selection and optional diagnostic traces."""
import argparse
import gzip
import inspect
import json
import os
from pathlib import Path
import sys
import time

import torch

STUDY = Path(os.environ['SOL_STUDY'])
POC = Path(os.environ['SOL_POC'])
sys.path.insert(0, str(POC / 'bench'))
import grid
import p2

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Unexpected reference runner at {old[:60]}')
    return source.replace(old, new)

def instrument():
    # Timestamp only the separate diagnostic graph. Leave the timed model and graph unchanged.
    source = inspect.getsource(grid.timeline_cell)
    source = replace_once(source, 'tracer[0] = T', '''tracer[0] = T
    T.stages = torch.zeros(3 + 2 * cfg.layers, dtype=torch.int64, device=dev)
    model.sol_tracer = T''')
    source = replace_once(source, 'ev = torch.cuda.Event()', 't_post = time.monotonic_ns()\n        ev = torch.cuda.Event()\n        t_event = time.monotonic_ns()')
    source = replace_once(source, 'ev.record()', 'ev.record()\n        t_record = time.monotonic_ns()')
    source = replace_once(source, 'if src is not None and getattr(src, "tr_pub", None) is not None:', '''r["calls"] = [t_post-t0,t_event-t0,t_record-t0]
        r["stages"] = [gt(s) for s in T.stages.tolist()]
        if src is not None and getattr(src, "tr_pub", None) is not None:''')
    source = replace_once(source, 'tracer[0] = None', 'tracer[0] = None\n    model.sol_tracer = None')
    exec(compile(source, '<sol-timeline>', 'exec'), grid.__dict__)
    class Model(grid.HSTU):
        sol_tracer = None
        def mark(self, index):
            t = self.sol_tracer
            if t is not None:
                t.E.stamp(t.stages[index:index+1])
        def embed(self, *args):
            out = super().embed(*args)
            self.mark(0)
            return out
        def uvqk(self, i, x):
            out = super().uvqk(i, x)
            self.mark(1+2*i)
            return out
        def finish(self, i, *args):
            out = super().finish(i, *args)
            self.mark(2+2*i)
            return out
        def head(self, x):
            self.mark(1+2*self.cfg.layers)
            out = super().head(x)
            self.mark(2+2*self.cfg.layers)
            return out
    return Model

def capture_cell(graph, pre, post, cfg, mode, hist):
    global profiling_started
    if not profiling_started:
        torch.cuda.cudart().cudaProfilerStart()
        profiling_started = True
    stream = torch.cuda.current_stream()
    event = torch.cuda.Event()
    for i in range(4):
        torch.cuda.nvtx.range_push(f'SOL|{cfg.name}|{len(hist)}|{hist[0]}|{mode}|{i}')
        pre(2100+i)
        graph.replay()
        post(2100+i)
        event.record(stream)
        event.synchronize()
        torch.cuda.nvtx.range_pop()

def run_selected(args, rank, world, extra, gpus=None):
    global profiling_started
    shape_plan = json.loads((STUDY/'plan.json').read_text())
    cells = shape_plan['all' if campaign_pass=='grid' else 'fine' if 'fine' in campaign_pass else 'focus']
    if campaign_pass.startswith('order-'):
        cells=json.loads((STUDY/'extra-order.json').read_text())
    if campaign_pass=='rest-kernels':
        covered={tuple(x) for x in shape_plan['focus']+shape_plan['fine']}
        cells=[x for x in shape_plan['all'] if tuple(x) not in covered]
    # Same cell sequence and same physical GPU for all strategies. Reverse on the second confirmation.
    if campaign_pass=='confirm2':
        cells = list(reversed(cells))
    modes = [mode] if mode=='verbs.t4s.tile' else ['recompute','local']
    output = STUDY/'measurements'/campaign_pass
    output.mkdir(exist_ok=True,parents=True)
    manifest = dict(job=os.environ.get('SLURM_JOB_ID'),node=os.uname().nodename,
        gpu=str(torch.cuda.get_device_properties(0).uuid),gpu_name=torch.cuda.get_device_name(0),
        python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,source=str(POC))
    (output/f'{mode}.environment.json').write_text(json.dumps(manifest,indent=2))
    previous = None
    model = None
    profile = 'kernels' in campaign_pass
    if profile:
        source = inspect.getsource(grid.run_cell)
        source = replace_once(source, '# estimate, then measure','''capture_cell(g, pre, post, cfg, mode, hist)
    # estimate, then measure''')
        grid.capture_cell = capture_cell
        exec(compile(source, '<sol-graph-profile>', 'exec'),grid.__dict__)
    Model = instrument() if not profile else grid.HSTU
    with torch.inference_mode():
        for cfg_name, batch, length in cells:
            for arm in modes:
                dest = output/f'{cfg_name}-{batch}-{length}-{arm}.json.gz'
                if dest.exists() and not profile: continue
                cfg = grid.CONFIGS[cfg_name]
                if previous != cfg_name:
                    del model
                    torch.cuda.empty_cache()
                    model = Model(cfg)
                    previous=cfg_name
                torch.manual_seed(20261207)
                # Preserve per-request samples of the independent, untraced primary measurement.
                rec = grid.run_cell(model, cfg, arm, [length]*batch,[256]*batch,args,extra)
                assert arm!='verbs.t4s.tile' or rec['check_bad_words']==0
                payload = dict(model=cfg_name, B=batch, L=length, mode=arm, environment=manifest, **rec)
                tmp=dest.with_suffix('.tmp')
                with gzip.open(tmp,'wt',compresslevel=3) as f: json.dump(payload,f,separators=(',',':'))
                tmp.replace(dest)
                print(f'{campaign_pass} {arm} {cfg_name} {batch} {length} {rec["host_mean_ms"]:.5f}',flush=True)
    if profile and profiling_started: torch.cuda.cudart().cudaProfilerStop()

if __name__=='__main__':
    mode, campaign_pass = sys.argv[1:]
    profiling_started=False
    source=replace_once(inspect.getsource(grid.run_cell),'res.update(clock="host",','res.update(host_samples_ms=host.tolist(), clock="host",')
    exec(compile(source, '<sol-plain-host-samples>', 'exec'), grid.__dict__)
    # inspect.getsource on the synthetic primary entry would fail in the profiler-specific edit.
    if 'kernels' in campaign_pass:
        from importlib import reload
        reload(grid)
    grid.run_grid = run_selected
    n = {'grid':(6,48,.22,7),'confirm1':(14,150,.55,10),'confirm2':(14,150,.55,10),'kernels':(1,1,.01,0),'fine-kernels':(1,1,.01,0),'rest-kernels':(1,1,.01,0),'order-kernels':(1,1,.01,0),'order-extra':(12,100,.45,10),'fine':(12,100,.45,10)}[campaign_pass]
    common=['--C','256','--isolated','--clock','host','--min-iters',str(n[0]),'--max-iters',str(n[1]),'--budget-s',str(n[2]),'--timeline',str(n[3]),'--out',str(STUDY/'unused')]
    if mode=='verbs.t4s.tile':
        sys.argv=['p2.py','--transport','verbs','--tuned','--p4','tile','--label',mode,'--nqp','4','--pool-gb','40','--local-gb','40',*common]
        p2.main()
    else:
        sys.argv=['grid.py',*common]
        grid.main()
