"""On-GPU ideal-link controls, adapted from the paired plain SoL experiments."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
from statistics import median
import time
import torch
from grid_spec import COARSE, BATCHES, TILE, CANDIDATES
ROOT = Path(os.environ['HPOC_RUN_OUTPUT'])/f'c{CANDIDATES}'
IDEAL = Path(os.environ['HPOC_PLAIN_CACHE'])/'ideal_build'
from hstu_poc.ext import ext
from hstu_poc.kvsource import LocalKV
from hstu_poc.model import Batch,HSTU,CONFIGS
from hstu_poc import attn_ext
BANDWIDTH = 50e9 * 4096 / 4122

def run(cfg_name,b,h,model):
    cfg=model.cfg
    seed=12345
    torch.manual_seed(seed)
    full=Batch([0]*b,[CANDIDATES]*b,new=[h]*b)
    cached=Batch([h]*b,[CANDIDATES]*b)
    ids=torch.randint(0,cfg.n_items,(full.total_k,),device='cuda')
    act=torch.randint(1,cfg.n_actions,(full.total_k,),device='cuda')
    act[full.cand_in_full]=0
    cid=ids[full.cand_in_full]
    kv=LocalKV(cfg); kv.setup(cached)
    def recompute(write=False):
        return model.forward_full(model.embed(ids,act,full.pos_full),full,kv_out=kv.kv if write else None)
    gold=recompute(write=True).clone()
    rows=max(128,math.ceil(cfg.layers*2*b*h/2048))
    rows=math.ceil(rows/64)*64
    steps=math.ceil(h/rows)
    per_row=b*cfg.kv_tok_bytes
    delays=torch.tensor([[round((i*h+min(h,(k+1)*rows))*per_row/BANDWIDTH*1e9)
                            for k in range(steps)] for i in range(cfg.layers)],device='cuda',dtype=torch.int64)
    ready=torch.zeros_like(delays)
    stamp=torch.zeros(2,dtype=torch.int64,device='cuda')
    E=ext()
    def calc(mode):
        if mode=='recompute':return recompute()
        def attn(i,q,K,V,batch,parent):
            return attn_ext.hstu_fwd(q,K,V,batch.cu_q,batch.cu_k,batch.max_q,batch.max_k,cfg.max_len,
                batch.num_targets,parent.alpha,kv_ready=(delays if mode=='peak_wire' else ready)[i].data_ptr(),
                kv_seq=stamp.data_ptr(),mode=8|(rows<<8))
        return model.forward_cached(model.embed(cid,None,cached.pos_q),cached,kv.kv,
                              attn_fn=None if mode=='local' else attn)
    eager_local=calc('local').clone()
    records={}
    for mode in ('local','ready','peak_wire','recompute'):
        def one():
            E.stamp(stamp[:1]); result=calc(mode); E.stamp(stamp[1:]);return result
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2): one()
        stream.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): result=one()
        event=torch.cuda.Event()
        gpu=[];host=[]
        for rep in range(max(16,min(83,int(.28/max(.0009,float(delays[-1,-1].item())/1e9))))):
            t=time.perf_counter_ns();graph.replay();event.record()
            while not event.query(): pass
            end=time.perf_counter_ns()
            a,z=stamp.tolist()
            if rep>=3:
                gpu.append((z-a)/1e3);host.append((end-t)/1e3)
        check=result.clone()
        assert bool(torch.isfinite(check).all())
        if mode in ('peak_wire','ready'):
            assert torch.equal(check,eager_local), (cfg_name,b,h,mode,(check-eager_local).abs().max().item())
        if mode=='recompute':assert torch.equal(check,gold)
        records[mode]=dict(gpu_us=gpu,host_us=host,output_abs_max_vs_full=(check.float()-gold.float()).abs().max().item())
        del graph,result
    assert min(records['peak_wire']['gpu_us'])>=int(delays[-1,-1].item())/1000
    return dict(model=cfg_name,B=b,L=h,rows=rows,steps=steps,nic_bytes_per_second=BANDWIDTH,
           last_deadline_ns=delays[-1,-1].item(),node=os.uname().nodename,
           gpu=str(torch.cuda.get_device_properties(0).uuid),job=os.environ['SLURM_JOB_ID'],modes=records)

def capture(c,b,h,model,publish):
    cfg=CONFIGS[c];torch.manual_seed(12345)
    full=Batch([0]*b,[CANDIDATES]*b,new=[h]*b);cached=Batch([h]*b,[CANDIDATES]*b)
    ids=torch.randint(0,cfg.n_items,(full.total_k,),device='cuda')
    act=torch.randint(1,cfg.n_actions,(full.total_k,),device='cuda')
    act[full.cand_in_full]=0;cid=ids[full.cand_in_full]
    kv=LocalKV(cfg);kv.setup(cached)
    def recompute(write=False):
        return model.forward_full(model.embed(ids,act,full.pos_full),full,kv_out=kv.kv if write else None)
    gold=recompute(write=True).clone()
    rows=64*math.ceil(max(128,math.ceil(cfg.layers*2*b*h/2048))/64);steps=math.ceil(h/rows)
    delays=torch.tensor([[round((layer*h+min(h,(i+1)*rows))*b*cfg.kv_tok_bytes/BANDWIDTH*1e9)
                          for i in range(steps)] for layer in range(cfg.layers)],device='cuda',dtype=torch.int64)
    zero=torch.zeros_like(delays);obs=torch.zeros_like(delays)
    ready=(1<<32)|0x7fffffff
    word=torch.full((cfg.layers,),ready,device='cuda',dtype=torch.int64)
    seq=torch.ones(1,device='cuda',dtype=torch.int32);stamp=torch.zeros(2,dtype=torch.int64,device='cuda')
    e=ext();side=torch.cuda.Stream(priority=-1)
    def stock_wait(i,q,K,V,batch,parent):
        return attn_ext.hstu_fwd(q,K,V,batch.cu_q,batch.cu_k,batch.max_q,batch.max_k,cfg.max_len,
                                 batch.num_targets,parent.alpha,kv_ready=word[i].data_ptr(),
                                 kv_seq=seq.data_ptr(),mode=4|(rows<<8))
    def forward(mode):
        e.stamp(stamp[:1])
        if mode=='recompute':v=recompute()
        else:v=model.forward_cached(model.embed(cid,None,cached.pos_q),cached,kv.kv,attn_fn=None if mode=='local' else stock_wait)
        e.stamp(stamp[1:])
        return v
    records={};gpu=torch.cuda.current_stream()
    for mode in ('local','ready','peak_wire','recompute'):
        word.fill_(ready);gpu.synchronize()
        with torch.cuda.stream(side):
            for _ in range(3):forward(mode)
        side.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):result=forward(mode)
        event=torch.cuda.Event();gs=[];hs=[];late=[];tail=[]
        due=delays if mode=='peak_wire' else zero
        budget=max(15,min(75,round(.30/max(.001,float(delays[-1,-1].item())/1e9))))
        for i in range(budget+4):
            if mode=='peak_wire':
                word.zero_();stamp.zero_();gpu.synchronize()
                err=publish(side.cuda_stream,stamp.data_ptr(),due.data_ptr(),word.data_ptr(),obs.data_ptr(),cfg.layers,steps)
                if err:raise RuntimeError(f'CUDA publisher launch returned {err}')
            t0=time.perf_counter_ns();graph.replay();event.record()
            while not event.query():pass
            dt=(time.perf_counter_ns()-t0)/1000
            if mode=='peak_wire':side.synchronize()
            s0,s1=stamp.tolist()
            if i>=4:
                hs.append(dt);gs.append((s1-s0)/1000)
                if mode=='peak_wire':
                    gap=obs-s0-due;low,high=torch.aminmax(gap)
                    assert low.item()>=0 and high.item()<1e8,(low,high)
                    assert s1>=int(obs[-1,-1].item()) and s1-s0>=int(due[-1,-1].item())
                    late.append(high.item()/1000);tail.append(gap[-1,-1].item()/1000)
        error=(result.float()-gold.float()).abs().max().item()
        if mode == "local":
            cached_reference = result.clone()
        elif mode in ("ready", "peak_wire"):
            assert torch.equal(result, cached_reference), (c, b, h, mode, error)
        else:
            assert torch.equal(result, gold)
        assert bool(torch.isfinite(result).all())
        records[mode]=dict(gpu_us=gs,host_us=hs,largest_tile_delay_us=late,last_tile_delay_us=tail,
                           max_abs_score_vs_full=error)
        del graph,result
    return dict(model=c,B=b,L=h,gpu=str(torch.cuda.get_device_properties(0).uuid),job=os.environ['SLURM_JOB_ID'],
                rows=rows,steps=steps,final_due_ns=int(delays[-1,-1].item()),modes=records)


def plan(model, available_only=False):
    by_shape={}
    for path in (ROOT/"data").glob(f"{model}-*.jsonl"):
        for line in path.open():
            r=json.loads(line)
            if r["mode"] in ("recompute",TILE): by_shape.setdefault((r["B"],r["L"]),{})[r["mode"]]=r["host_mean_ms"]
    for b in BATCHES:
        for h in COARSE:
            arms=by_shape.get((b,h), {})
            if available_only and not {TILE, "recompute"}.issubset(arms):
                continue
            cfg=CONFIGS[model]
            wire=b*h*cfg.layers*cfg.kv_tok_bytes/BANDWIDTH*1000
            if wire<=arms["recompute"]<arms[TILE]:
                yield b,h

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("method",choices=("deadlines","publisher"))
    parser.add_argument("models",nargs="+",choices=("S","M","L"))
    parser.add_argument("--available-only",action="store_true",help="Run controls for completed physical measurement pairs")
    args=parser.parse_args()
    which,models=args.method,args.models
    torch.cuda.set_device(0)
    ext()
    lib=IDEAL/"build/hpoc_attn.so" if which=="deadlines" else Path(os.environ['HPOC_ATTN_BUILD_DIR'])/'hpoc_attn.so'
    torch.ops.load_library(str(lib));attn_ext._mod=str(lib)
    if which=="publisher":
        handle=ctypes.CDLL(str(IDEAL/"publisher.so"));publish=handle.launch_pub
        publish.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*2;publish.restype=ctypes.c_int
    dest=ROOT/"controls"/which;dest.mkdir(exist_ok=True,parents=True)
    with torch.inference_mode():
        for c in models:
            torch.manual_seed(19231)
            model=HSTU(CONFIGS[c]);model.action_emb[0].zero_()
            for b,h in plan(c, args.available_only):
                path=dest/f"{c}-{b}-{h}.json"
                if path.exists():continue
                rec=run(c,b,h,model) if which=="deadlines" else capture(c,b,h,model,publish)
                rec["C"]=CANDIDATES
                tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(rec));tmp.replace(path)
                print(which,c,b,h,[(k,round(median(v["gpu_us"]),2)) for k,v in rec["modes"].items()],flush=True)
                torch.cuda.empty_cache()
            del model
