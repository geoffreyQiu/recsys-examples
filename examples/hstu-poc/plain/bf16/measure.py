"""Isolated CUDA Graph measurements for the BF16 C1024/C2048 studies."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys
import torch
from grid_spec import BATCHES, CANDIDATES, COARSE, BASIC, TILE, RAW, extended, test_histories

root=Path(os.environ['HPOC_RUN_OUTPUT'])/f'c{CANDIDATES}'
import grid
import p2

def trials(model,backend,phase):
    for b in BATCHES:
        for h in test_histories(model):
            if backend!="reference" and extended(model,b,h)!=(phase=="extended"):
                continue
            if backend=="reference":
                modes=["recompute","local"] if h in COARSE else ["recompute"]
            elif backend=="raw":
                modes=[RAW] if h in COARSE else []
            else:
                modes=[TILE]
                if h in COARSE:
                    modes.insert(b.bit_length()%2,BASIC)
                    if b<=8 and h<=4096:
                        modes.append("basic-repeat")
            for mode in modes:
                yield b,h,mode

def measure(a,rank,world,extra,gpus=None):
    assert rank==0 and world==1
    cfg=grid.CONFIGS[options.model]
    torch.manual_seed(19231)
    model=grid.HSTU(cfg)
    head=model.head
    def capture_output(x):
        model.probe_output=head(x)
        return model.probe_output
    model.head=capture_output
    state=set()
    for line in dest.read_text().splitlines() if dest.exists() else []:
        r=json.loads(line)
        assert r["C"]==CANDIDATES and r["model"]==options.model
        state.add((r["B"],r["L"],r["mode"]))
    dev=torch.cuda.get_device_properties(0)
    meta=dict(model=options.model,C=CANDIDATES,job=os.environ["SLURM_JOB_ID"],node=socket.gethostname(),gpu=str(dev.uuid),gpu_name=dev.name)
    with torch.inference_mode(),dest.open("a",buffering=1) as stream:
        for b,h,mode in cases:
            if (b,h,mode) in state:continue
            basic=mode in (BASIC,"basic-repeat")
            a.p4="5a" if basic else "tile"
            actual=BASIC if basic else mode
            publication={}
            def make(conf):
                src=extra["engine"](conf)
                if options.backend=="verbs":
                    src.v.set_spin(not basic)
                    src.v.set_inline_post(not basic)
                if mode==RAW:
                    src.pre_launch=True
                    assert src.raw_post_v==2
                publication["source"]=src
                return src
            torch.manual_seed(100000*b+h)
            torch.cuda.reset_peak_memory_stats()
            value=grid.run_cell(model,cfg,actual,[h]*b,[CANDIDATES]*b,a,{actual:make} if options.backend!="reference" else {})
            assert value["score_count"]==b*CANDIDATES*8 and value["clock"]=="host" and len(value["host_samples_ms"])==value["n"]
            if options.backend!="reference":
                assert value["bytes"]==b*h*cfg.layers*cfg.kv_tok_bytes and value["check_bad_words"]==0
            group=getattr(publication.get("source"),"tile_rows",0)
            stream.write(json.dumps(dict(**meta,B=b,L=h,mode=mode,publication_rows=group,phase=options.phase,**value),separators=(",",":"))+"\n")
            print(options.model,b,h,mode,round(value["host_mean_ms"],4),flush=True)
            model.probe_output=None
            publication.clear()
            torch.cuda.empty_cache()

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=["S","M","L"])
    ap.add_argument("backend",choices=["verbs","raw","reference"])
    ap.add_argument("phase",choices=["regular","extended"])
    ap.add_argument("--batch", type=int, choices=BATCHES, help="Measure one batch size from the campaign grid")
    ap.add_argument("--history", type=int, help="Measure one history length from the campaign grid")
    options=ap.parse_args()
    cases = [
        (b, h, mode) for b, h, mode in trials(options.model, options.backend, options.phase)
        if (options.batch is None or options.batch == b) and (options.history is None or options.history == h)
    ]
    if not cases:
        ap.error("No campaign shape matches this model, backend, phase, batch and history")
    dest=root/"data"/f"{options.model}-{options.backend}-{options.phase}.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    from hstu_poc.ext import ext
    from hstu_poc import attn_ext
    attn_ext.ATTN=str(Path(os.environ['HPOC_FP8_BASE'])/'stock-input'/'attn')
    ext()
    attn_ext.attn_ext()
    grid.run_grid=measure
    common=["--C",str(CANDIDATES),"--isolated","--clock","host","--budget-s",".30","--min-iters","8","--max-iters","64","--out",str(dest)+".unused"]
    if options.backend=="reference":
        sys.argv=["grid.py",*common]
        grid.main()
    else:
        size,pool=(67 if CANDIDATES==1024 else 68,80) if options.phase=="extended" else (40,40)
        sys.argv=["p2.py","--transport",options.backend,"--nqp","4","--tuned","--p4","tile","--label","engine",
                  "--local-gb",str(size),"--pool-gb",str(pool),*common]
        p2.main()
