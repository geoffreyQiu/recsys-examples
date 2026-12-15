"""Test tagged system/device acquires with poisoned landing buffers and real delayed publications."""
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

from codec import ROWS, pack, unpack
from fused import attention_full
from hstu_poc.model import Batch, CONFIGS, HSTU
from validate import metrics, stock


@triton.jit
def _publish(P, val):
    tl.inline_asm_elementwise("st.release.sys.global.u64 [$1], $2; mov.u32 $0, 0;",
                              "=r,l,l", [P,val.to(tl.uint64)], tl.uint32,is_pure=False, pack=1)


@triton.jit
def _timer(step):
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;","=l,r",[step],
                                     tl.uint64,is_pure=False,pack=1)


@triton.jit
def _delayed_copy(K,V,DK,DV,P,B:tl.constexpr,N:tl.constexpr,W:tl.constexpr,X:tl.constexpr):
    # The producer CTA becomes resident before any consumer. Reverse order matches the IB paths.
    ix = tl.arange(0,X)
    for step in range(tl.cdiv(N,2)):
        begin = _timer(step)
        now = begin
        delay = tl.where(step==0, 10000000, 100000)
        while now-begin < delay:
            now = _timer(step)
        end = N-step*2
        start = tl.maximum(0,end-2)
        for batch in range(B):
            for c in range(tl.cdiv((end-start)*W,X)):
                x = c*X+ix
                offset = (batch*N+start)*W+x
                mask = x < (end-start)*W
                tl.store(DK+offset,tl.load(K+offset,mask,0),mask)
                tl.store(DV+offset,tl.load(V+offset,mask,0),mask)
        tl.inline_asm_elementwise("fence.acq_rel.sys; mov.u32 $0, 0;","=r,r",[step],
                                  tl.int32,is_pure=False,pack=1)
        tl.debug_barrier()
        _publish(P,(tl.full((),7,tl.uint64)<<32)|(step+1).to(tl.uint64))
        tl.debug_barrier()


def check(model,b,h,c,g):
    heads,d = model.cfg.heads,model.cfg.head_dim
    torch.manual_seed(123+h)
    def rand(*shape):
        return torch.randn(shape,dtype=torch.bfloat16,device='cuda')
    q,k,v = (rand(b*c,heads,d) for _ in range(3))
    kh,vh = (rand(b,h,heads,d) for _ in range(2))
    pk,pv = pack(kh,g),pack(vh,g)
    dk,dv = torch.empty_like(pk),torch.empty_like(pv)
    ref = stock(model,q,k,v,unpack(pk,h,heads,d,g),unpack(pv,h,heads,d,g))
    meta = Batch([h]*b,[c]*b)
    ck = q.new_full((meta.total_k,heads,d),float('nan'))
    cv = torch.full_like(ck,float('nan'))
    ck.index_copy_(0,meta.q_dst,k)
    cv.index_copy_(0,meta.q_dst,v)
    local = attention_full(q,ck,cv,pk,pv,meta,g)
    err = metrics(local,ref)
    assert err['rel_l2'] < .001, (b,h,c,g,err)
    producer = torch.cuda.Stream(priority=-1)
    main = torch.cuda.current_stream()
    ready = torch.zeros(1,dtype=torch.int64,device='cuda')
    seq = torch.full((1,),7,dtype=torch.int32,device='cuda')
    n,width = pk.shape[1:]
    rows = 2*ROWS
    steps = triton.cdiv(n,2)
    for w in (1,2):
        ready.fill_((7<<32)|steps)
        # Warm the consumer dispatch and capture it to remove Python/KV preparation latency
        # between queuing the delayed producer and launching the consumer.
        attention_full(q,ck,cv,dk,dv,meta,g,wait=w,ready=ready,seq=seq,pubrows=rows)
        main.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = attention_full(q,ck,cv,dk,dv,meta,g,wait=w,ready=ready,seq=seq,pubrows=rows)
        main.synchronize()
        dk.fill_(127)
        dv.fill_(127)
        ready.fill_((6<<32)|0x7fffffff)
        main.synchronize()
        done = torch.cuda.Event()
        with torch.cuda.stream(producer):
            _delayed_copy[(1,)](pk,pv,dk,dv,ready,b,n,width,256,num_warps=4)
            done.record()
        graph.replay()
        assert not done.query(), "delayed publication completed before the consumer was queued"
        assert torch.equal(out,local), (model.cfg.name,b,h,g,w)
        producer.synchronize()
    return dict(model=model.cfg.name,B=b,H=h,C=c,G=g,splits=1,impl=err,
                tagged_acquires=['system','gpu'])


if __name__ == '__main__':
    models=sys.argv[1:] or ['M','S','L']
    cases=[]
    with torch.inference_mode():
        for name in models:
            model=HSTU(CONFIGS[name])
            for b,h,c,g in ((1,65,31,1),(2,131,129,16),(1,4097,1024,32),(4,1024,1024,1)):
                cases.append(check(model,b,h,c,g))
                print('passed delayed publication',name,b,h,g,flush=True)
    path=Path('data')/('readiness-'+'-'.join(models)+'.json')
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(cases,indent=2)+'\n')
    temp.replace(path)
