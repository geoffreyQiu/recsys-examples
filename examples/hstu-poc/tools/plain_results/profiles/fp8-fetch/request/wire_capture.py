"""Trace actual verbs completions/publications beside same-replay CUDA attention brackets."""
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns
import torch
import capture

WORKER_FILE=Path(sys.argv[3]).with_suffix(".worker.jsonl")

def worker_replays(graph,pre,post,src,cfg,hist,model):
    ref=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    ref.record();end.record();end.synchronize()
    for i in range(24):
        pre(i);graph.replay();post(i);end.record();end.synchronize()
    src.v.set_trace(True)
    try:
        with WORKER_FILE.open("a") as file:
            for i in range(17):
                src.v.wait_idle()
                # Tightly bound an otherwise idle CUDA timing event in the CPU monotonic clock,
                # before any request work. All layer brackets refer to this same completed anchor.
                before=monotonic_ns()
                ref.record()
                while not ref.query():pass
                after=monotonic_ns()
                t0=monotonic_ns()
                pre(4000+i)
                t1=monotonic_ns()
                graph.replay()
                t2=monotonic_ns()
                post(4000+i)
                t3=monotonic_ns()
                end.record()
                while not end.query():pass
                t4=monotonic_ns()
                src.v.wait_idle()
                tr=src.v.trace_read()
                pubs=[[int(tr[7+3*j]),int(tr[8+3*j]),(int(tr[9+3*j])-t0)/1000] for j in range(tr[6])]
                assert pubs and len({r[0] for r in pubs})==cfg.layers
                if i:
                    map_us=lambda e:((before+after)/2-t0)/1000+ref.elapsed_time(e)*1000
                    r=dict(model=cfg.name,H=hist[0],B=1,C=1024,replay=i,token_rows_per_publication=src.tile_rows,
                      packed_request_bytes=src.bytes_moved(),clock_uncertainty_us=(after-before)/2000,
                      host_us=(t4-t0)/1000,pre_done_us=(t1-t0)/1000,launch_done_us=(t2-t0)/1000,post_done_us=(t3-t0)/1000,
                      worker={name:(int(val)-t0)/1000 if val else None for name,val in zip(("first_post_begin","first_post_end","worker_pick","first_successful_poll","worker_done","rest_post_end"),tr[:6])},
                      publication_layer_rows_us=pubs,attention_gpu_us=[[l,map_us(begin),map_us(done)] for l,(begin,done) in enumerate(src.readable_attention_events)],
                      output_event_us=map_us(end))
                    file.write(json.dumps(r)+"\n")
    finally:
        src.v.set_trace(False)


if __name__=="__main__":
    capture.EVENTS=True
    capture.extra_replays=worker_replays
    capture.physical.oracle_cell=capture.instrumented_cell
    capture.physical.main()
