"""Counterfactual on the same GPU: real cached HSTU graph, ideal per-tile arrival deadlines in GPU time."""
import importlib.util
import gzip
import json
import math
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

import torch
from hstu_poc.ext import ext
from hstu_poc.kvsource import LocalKV
from hstu_poc.model import Batch, HSTU, CONFIGS
from hstu_poc import attn_ext

ROOT = Path(os.environ['SOL_STUDY'])
POC = Path(os.environ['SOL_POC'])
BANDWIDTH = 50e9*4096/4122

def build():
    dest=ROOT/'ideal_build'
    dest.mkdir(exist_ok=True)
    source=dest/'attn'
    if not source.exists():
        shutil.copytree(POC/'attn', source)
    file='hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp'
    original=(POC/'attn'/file).read_text()
    marker='    auto tile_wait = [&](int nb) {'
    wait='''
      // Counterfactual only. Data already reside in HBM. Release each reverse-history step
      // at its ideal physical payload time measured from the graph's first timestamp.
      if (kv_tile_mode == 8) {
        const int start = nb * static_cast<int>(get<1>(TileShape_MNK{}));
        if (start < kv_hist_len) {
          const int need = (kv_hist_len - start + kv_tile_rows - 1) / kv_tile_rows;
          if (kv_got < need) {
            const auto* due = reinterpret_cast<const unsigned long long*>(mainloop_params.kv_ready);
            const auto begin = *reinterpret_cast<const unsigned long long*>(mainloop_params.kv_seq);
            const int steps = (kv_hist_len + kv_tile_rows - 1) / kv_tile_rows;
            if (hpoc_gtimer() >= begin + due[steps-1]) {
              kv_got = steps;
            } else {
              while (hpoc_gtimer() < begin + due[need-1]) {}
              kv_got = need;
            }
          }
        }
      }'''
    assert original.count(marker)==1
    target=source/file
    new=original.replace(marker, marker+wait)
    if target.read_text()!=new: target.write_text(new)
    attn_ext.ATTN=str(source)
    attn_ext.BUILD=str(dest/'build')
    attn_ext.attn_ext(True)

def run(cfg_name,b,h,model):
    cfg=model.cfg
    seed=12345
    torch.manual_seed(seed)
    full=Batch([0]*b,[256]*b,new=[h]*b)
    cached=Batch([h]*b,[256]*b)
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

if __name__=='__main__':
    build()
    out=ROOT/'ideal'
    out.mkdir(exist_ok=True)
    plan=json.loads((ROOT/'plan.json').read_text())
    c0=None
    with torch.inference_mode():
        stages=sys.argv[1:] or ['focus','fine']
        target=[x for stg in stages for x in (json.loads((ROOT/'order-shapes.json').read_text()) if stg=='order' else plan[stg])]
        if 'order' in stages:
            # The primary measurements are complete by this stage. Also test every
            # newly discovered physical loss whose bytes alone would fit.
            for c,b,h in plan['all']+plan['focus']+plan['fine']+json.loads((ROOT/'extra-order.json').read_text()):
                if [c,b,h] in target or (out/f'{c}-{b}-{h}.json').exists():continue
                values={m:[] for m in ('verbs.t4s.tile','recompute')}
                for phase in ('grid','confirm1','confirm2','fine','order-extra'):
                    files={m: ROOT/'measurements'/phase/f'{c}-{b}-{h}-{m}.json.gz' for m in values}
                    if all(p.exists() for p in files.values()):
                        for m,p in files.items():
                            with gzip.open(p) as f:values[m].append(1e3*json.load(f)['host_mean_ms'])
                wire=b*h*{'S':6144,'M':32768,'L':65536}[c]/BANDWIDTH*1e6
                if values['recompute'] and wire<=statistics.median(values['recompute'])<statistics.median(values['verbs.t4s.tile']):
                    target.append([c,b,h])
        for c,b,h in target:
            path=out/f'{c}-{b}-{h}.json'
            if path.exists(): continue
            if c0!=c:
                model=HSTU(CONFIGS[c])
                model.action_emb[0].zero_()
                c0=c
            r=run(c,b,h,model)
            tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r));tmp.replace(path)
            print('ideal',c,b,h,*(round(statistics.median(a['gpu_us']),1) for a in r['modes'].values()),flush=True)
    if 'order' in stages:
        # Start a fresh process so its mode-4 attention comes from the ordinary POC binary.
        os.execl(sys.executable,sys.executable,str(ROOT/'publisher.py'))
