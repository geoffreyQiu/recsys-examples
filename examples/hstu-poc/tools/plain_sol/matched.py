"""End-to-end semantic control: identical users, candidates, model, and real history K/V on the remote host."""
import json
import os
from pathlib import Path
import statistics
import time
import torch
from hstu_poc import dist as hd
from hstu_poc.ext import ext
from hstu_poc.kvsource import LocalKV, VerbsKVSource
from hstu_poc.model import Batch, CONFIGS, HSTU

def one(c,b,h,model,tr,infer,E):
    cfg=CONFIGS[c]; torch.manual_seed(12345)
    full=Batch([0]*b,[256]*b,new=[h]*b);cached=Batch([h]*b,[256]*b)
    ids=torch.randint(0,cfg.n_items,(full.total_k,),device='cuda')
    act=torch.randint(1,cfg.n_actions,(full.total_k,),device='cuda')
    act[full.cand_in_full]=0;cid=ids[full.cand_in_full]
    ref=LocalKV(cfg);ref.setup(cached)
    def recompute(write=False):
        return model.forward_full(model.embed(ids,act,full.pos_full),full,kv_out=ref.kv if write else None)
    full_ref=recompute(write=True).clone()
    if infer:
        src=VerbsKVSource(cfg,tr,E,40*2**30).p4_init('tile');src.variants=1;src.setup(cached)
        plan=src.tables[0].tolist()
    else:plan=None
    plan=hd.bcast(plan)
    if not infer:
        pool=tr.local()
        for j,(remote,_,size,_) in enumerate(plan):
            i,u,kv=j//(2*b),(j//2)%b,j%2
            view=ref.kv(i)[kv][cached.k_off[u]:cached.k_off[u]+h].flatten().view(torch.uint8)
            assert view.numel()==size
            pool[remote:remote+size].copy_(view)
    torch.cuda.synchronize();hd.barrier()
    if not infer:
        hd.barrier();ref.release();return
    def cached_local():return model.forward_cached(model.embed(cid,None,cached.pos_q),cached,ref.kv)
    def fetch():
        src.start()
        out=model.forward_cached(model.embed(cid,None,cached.pos_q),cached,src.kv,attn_fn=src.attn_fn)
        src.end()
        return out
    forms={'recompute':recompute,'local':cached_local,'verbs.t4s.tile':fetch}
    graphs={};outputs={}
    st=torch.cuda.Stream();st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for name,call in forms.items():
            for i in range(2):
                if name=='verbs.t4s.tile':src.pre_replay(i)
                call()
                if name=='verbs.t4s.tile':src.post_replay(i)
                st.synchronize()
    torch.cuda.current_stream().wait_stream(st);torch.cuda.synchronize()
    for name,call in forms.items():
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):outputs[name]=call()
        graphs[name]=g
    src.eager=False
    events={k:(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for k in forms}
    times={k:[] for k in forms}; gpu={k:[] for k in forms}
    seq=0
    n=max(15,min(86,int(.40/(.0008+b*h*cfg.layers*cfg.kv_tok_bytes/49.68e9))))
    # Alternate the execution order across the replicates, then fully drain each individual request.
    for rep in range(n):
        names=list(forms)
        order=names[rep%3:]+names[:rep%3]
        if (rep//3)%2:order.reverse()
        for name in order:
            start,end=events[name]
            t=time.perf_counter_ns();start.record()
            if name=='verbs.t4s.tile':seq+=1;src.pre_replay(seq)
            graphs[name].replay()
            if name=='verbs.t4s.tile':src.post_replay(seq)
            end.record()
            while not end.query():pass
            z=time.perf_counter_ns()
            if rep>=3:
                times[name].append((z-t)/1000);gpu[name].append(start.elapsed_time(end)*1000)
    # Verify every K/V element of each user's history in every layer, and all candidate scores.
    good=all(torch.equal(src.kv(i)[j][off:off+h],ref.kv(i)[j][off:off+h])
                 for i in range(cfg.layers) for j in range(2) for off in cached.k_off)
    out=outputs['verbs.t4s.tile']
    matches_local=torch.equal(out,outputs['local'])
    assert good and matches_local and torch.equal(outputs['recompute'],full_ref)
    assert bool(torch.isfinite(out).all())
    delta=(out.float()-full_ref.float()).abs()
    record=dict(model=c,B=b,L=h,job=os.environ['SLURM_JOB_ID'],gpu=str(torch.cuda.get_device_properties(0).uuid),
           node=os.uname().nodename,kv_equal=good,scores_equal_local=matches_local,score_max_abs_vs_full=delta.max().item(),
           score_mean_abs_vs_full=delta.mean().item(),score_bit_equal_fraction_vs_full=(out==full_ref).float().mean().item(),
           all_score_count=out.numel(),host_us=times,gpu_event_us=gpu)
    src.release();ref.release();hd.barrier()
    return record

def main():
    rank,world,idx=hd.init();assert world==2 and idx==0
    root=Path(os.environ['SOL_STUDY']);out=root/'matched_inputs';out.mkdir(exist_ok=True)
    E=ext();infer=rank==0
    tr=E.VerbsKV('mlx5_0',(10 if infer else 40)*2**30,infer,4,64,0,48)
    infos=hd.gather(tr.local_info());tr.connect(infos[1-rank])
    if infer:tr.set_spin(True);tr.set_inline_post(True)
    previous=None
    with torch.inference_mode():
        plan=json.loads((root/'plan.json').read_text())
        for c,b,h in plan['focus']+plan['fine']:
            p=out/f'{c}-{b}-{h}.json'
            if hd.bcast(p.exists() if infer else None):continue
            if c!=previous:
                model=HSTU(CONFIGS[c]);model.action_emb[0].zero_();previous=c
            r=one(c,b,h,model,tr,infer,E)
            if infer:
                tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r));tmp.replace(p)
                print('same inputs',c,b,h,'max score difference',r['score_max_abs_vs_full'],flush=True)
    tr.destroy()
    torch.distributed.destroy_process_group()
if __name__=='__main__':
    main()
    if os.environ.get('SOL_MATCHED_ONLY')!='1':
        os.execl('/bin/bash','bash','-ec','python campaign.py verbs.t4s.tile fine && bash step.sh verbs.t4s.tile fine-kernels && exec bash step.sh verbs.t4s.tile rest-kernels')
