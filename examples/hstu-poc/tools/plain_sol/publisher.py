"""Independent ideal-link control with the unchanged CPU-verbs attention binary.

One pre-launched GPU thread acts as a clocked NIC. Only this counterfactual uses it.
The normal model graph has no extra publisher, no clock-gate modification and no host posts.
"""
import ctypes
import json
import math
import os
import statistics as st
import subprocess
import time
from pathlib import Path

import torch
from ideal import BANDWIDTH, ROOT, CONFIGS, HSTU, LocalKV, Batch, attn_ext, ext

def build():
    path=ROOT/'publisher.cu';lib=ROOT/'ideal_build'/'publisher.so'
    if not lib.exists() or lib.stat().st_mtime<path.stat().st_mtime:
        subprocess.run(['nvcc','-O3','-std=c++17','-arch=sm_90','-shared','-Xcompiler','-fPIC',str(path),'-o',str(lib)],check=True)
    handle=ctypes.CDLL(str(lib));fn=handle.launch_pub
    fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*2
    fn.restype=ctypes.c_int
    return fn

def capture(c,b,h,model,publish):
    cfg=CONFIGS[c];torch.manual_seed(12345)
    full=Batch([0]*b,[256]*b,new=[h]*b);cached=Batch([h]*b,[256]*b)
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
        assert error==0,(c,b,h,mode,error)
        records[mode]=dict(gpu_us=gs,host_us=hs,largest_tile_delay_us=late,last_tile_delay_us=tail,
                           max_abs_score_vs_full=error)
        del graph,result
    return dict(model=c,B=b,L=h,gpu=str(torch.cuda.get_device_properties(0).uuid),job=os.environ['SLURM_JOB_ID'],
                rows=rows,steps=steps,final_due_ns=int(delays[-1,-1].item()),modes=records)

def main():
    pub=build();dest=ROOT/'publisher';dest.mkdir(exist_ok=True)
    plan=json.loads((ROOT/'plan.json').read_text())
    cases={('M',1,4096),('S',1,512),('S',1,8192),('L',1,1024)}
    for c,b,h in plan['focus']+plan['fine']+json.loads((ROOT/'order-shapes.json').read_text()):
        p=ROOT/'ideal'/f'{c}-{b}-{h}.json'
        if not p.exists():continue
        t=json.loads(p.read_text())['modes']
        delta=lambda a,z:st.median(t[a]['gpu_us'])-st.median(t[z]['gpu_us'])
        if abs(delta('peak_wire','recompute'))<250:cases.add((c,b,h))
    prev=None
    with torch.inference_mode():
        for c,b,h in sorted(cases):
            path=dest/f'{c}-{b}-{h}.json'
            if path.exists():continue
            if c!=prev:model=HSTU(CONFIGS[c]);model.action_emb[0].zero_();prev=c
            r=capture(c,b,h,model,pub)
            tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r));tmp.replace(path)
            print('stock attention ideal',c,b,h,*(round(st.median(v['gpu_us']),1) for v in r['modes'].values()),flush=True)

if __name__=='__main__':main()
