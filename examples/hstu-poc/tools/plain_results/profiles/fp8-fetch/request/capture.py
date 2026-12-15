"""Replay the unmodified, installed FP8 graph with live IB reads and a matched all-ready control."""
import inspect
import json
import os
from pathlib import Path
import sys
import textwrap
import time

import torch
import physical

TRACE = os.environ.get("GAP_NSYS") == "1"
STARTED = False
EVENTS = os.environ.get("GAP_CUDA_EVENTS") == "1"
EVENT_FILE = Path(sys.argv[3]).with_suffix(".attnevents.jsonl")


def attach_events(src, cfg):
    native = src.attn_fn
    pairs = [(torch.cuda.Event(enable_timing=True,external=True),
              torch.cuda.Event(enable_timing=True,external=True)) for _ in range(cfg.layers)]
    def bracket(layer,*args,**kwargs):
        if not torch.cuda.is_current_stream_capturing():
            return native(layer,*args,**kwargs)
        begin,end=pairs[layer]
        begin.record()
        out=native(layer,*args,**kwargs)
        end.record()
        return out
    src.attn_fn=bracket
    src.readable_attention_events=pairs

OUTPUT = Path(sys.argv[3]).with_suffix(".replays.jsonl")


def extra_replays(graph, pre, post, src, cfg, hist, model):
    global STARTED
    last = torch.cuda.Event(enable_timing=True)
    first = torch.cuda.Event(enable_timing=True)
    first.record()
    last.record()
    last.synchronize()
    trial_ids = {}
    rows = []
    event_rows = []

    def one(arm, generation, sample):
        # Every graph increments its own device sequence. Both controls post the same
        # rotating physical KV, use the same graph and keep the original wait instructions.
        # In all-ready, the worker finishes and publishes *before* the measured request.
        if arm == "all-ready":
            pre(generation)
            post(generation)
            src.v.wait_idle()
        nvtx = TRACE and sample >= 0
        mk = lambda phase: torch.cuda.nvtx.range_push(phase)
        if nvtx:
            mk(f"REQ|{cfg.name}|{hist[0]}|{arm}|{sample}")
        t0 = time.perf_counter_ns()
        first.record()
        if nvtx:
            mk("POST_FIRST")
        if arm == "physical":
            pre(generation)
        t_pre = time.perf_counter_ns()
        if nvtx:
            torch.cuda.nvtx.range_pop()
            mk("GRAPH_REPLAY")
        graph.replay()
        t_launch = time.perf_counter_ns()
        if nvtx:
            torch.cuda.nvtx.range_pop()
            mk("POST_REST")
        if arm == "physical":
            post(generation)
        t_post = time.perf_counter_ns()
        if nvtx:
            torch.cuda.nvtx.range_pop()
        last.record()
        while not last.query():
            pass
        t_done = time.perf_counter_ns()
        if nvtx:
            torch.cuda.nvtx.range_pop()
        if sample >= 0:
            rows.append(dict(model=cfg.name,H=hist[0],B=1,C=1024,arm=arm,replay=sample,
                generation=generation,nsys=TRACE,
                host_us=(t_done-t0)/1000,record_pre_us=(t_pre-t0)/1000,replay_call_us=(t_launch-t_pre)/1000,
                post_us=(t_post-t_launch)/1000,record_wait_us=(t_done-t_post)/1000,
                event_us=first.elapsed_time(last)*1000))
            if EVENTS:
                for layer,(lo,hi) in enumerate(src.readable_attention_events):
                    event_rows.append(dict(model=cfg.name,B=1,H=hist[0],C=1024,arm=arm,replay=sample,layer=layer,
                        first_event_to_begin_us=first.elapsed_time(lo)*1000,attention_us=lo.elapsed_time(hi)*1000,
                        first_event_to_end_us=first.elapsed_time(hi)*1000))
    for i in range(24):
        one("physical",i,-1)
        one("all-ready",i,-1)
    if TRACE and not STARTED:
        torch.cuda.cudart().cudaProfilerStart()
        STARTED = True
    n = 8 if TRACE else 48
    for i in range(n):
        arms = ("physical","all-ready") if i%2==0 else ("all-ready","physical")
        gen = i + 3000
        for arm in arms:
            one(arm,gen,i)
            if i < 8:
                score = physical.digest(model.probe_output)
                if score != trial_ids.setdefault(gen,score):
                    raise ValueError(f"Physical/preposted score mismatch: {cfg.name} H{hist[0]} gen {gen}")
    if EVENTS:
        with EVENT_FILE.open("a") as file:
            for row in event_rows:
                file.write(json.dumps(row)+"\n")
    with OUTPUT.open("a") as file:
        for row in rows:
            file.write(json.dumps(row)+"\n")


def instrumented_cell():
    source = textwrap.dedent(inspect.getsource(physical.grid.run_cell))
    anchor = '    res["score_count"] = scores.numel()'
    if source.count(anchor)!=1:
        raise RuntimeError("Review capture point on updated benchmark.")
    source = source.replace(anchor,anchor+'''
    if args.verify_banks:
        res["reference_digests"]=verify_rotating(g,pre,post,src,model,items,b,scores)
    extra_replays(g,pre,post,src,cfg,hist,model)
''')
    if EVENTS:
        setup='        src.setup(b)'
        if source.count(setup)!=1:
            raise RuntimeError("Review attention event brackets on updated graph")
        source=source.replace(setup,setup+"\n        attach_events(src,cfg)")
    namespace={**physical.grid.__dict__,"attach_events":attach_events,"verify_rotating":physical.banks.verify,"extra_replays":extra_replays}
    exec(compile(source,"<installed graph with post-measurement probes>","exec"),namespace)
    return namespace["run_cell"]


if __name__=="__main__":
    physical.oracle_cell = instrumented_cell
    try:
        physical.main()
    finally:
        if STARTED:
            torch.cuda.cudart().cudaProfilerStop()
