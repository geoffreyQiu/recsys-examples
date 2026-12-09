"""Profile matched real-KV graphs under blocked and interleaved isolated execution for M/4K and crossover cells."""
import inspect,json,os,time,statistics as st
from pathlib import Path
import torch
import matched
from hstu_poc import dist as hd
from hstu_poc.ext import ext
from hstu_poc.model import HSTU,CONFIGS

prof_started=False
def trace(ctx,graphs,src,events):
    global prof_started
    c,b,h=ctx;seq=0
    def step(name,label=None):
        nonlocal seq
        if label:torch.cuda.nvtx.range_push(label)
        start,end=events[name]
        t=time.perf_counter_ns()
        start.record()
        if name=='verbs.t4s.tile':seq+=1;src.pre_replay(seq)
        graphs[name].replay()
        if name=='verbs.t4s.tile':src.post_replay(seq)
        end.record();end.synchronize()
        finish=time.perf_counter_ns()
        if label:torch.cuda.nvtx.range_pop()
        return (finish-t)/1000,start.elapsed_time(end)*1000
    def warm(arms):
        start=time.perf_counter();r=0
        while r<3 or time.perf_counter()-start<1.3:
            for name in arms:step(name)
            r+=1
    names=['recompute','local','verbs.t4s.tile']
    times={k:[] for k in names};gtime={k:[] for k in names}
    for kind in ('blocked','rotate'):
        for arms in ([names] if kind=='rotate' else [[k] for k in names]):
            warm(arms)
            if not prof_started:
                torch.cuda.cudart().cudaProfilerStart();prof_started=True
            for j in range(4):
                for name in arms:
                    a,z=step(name,f'SOL|{c}|{b}|{h}|{kind}-{name}|{j}')
                    times[name].append(a);gtime[name].append(z)
    return times,gtime

def main():
    rank,world,idx=hd.init();assert world==2 and idx==0
    root=Path(os.environ['SOL_STUDY']);out=root/'order_profiles';out.mkdir(exist_ok=True)
    E=ext();infer=rank==0
    tr=E.VerbsKV('mlx5_0',(10 if infer else 40)*2**30,infer,4,64,0,48)
    infos=hd.gather(tr.local_info());tr.connect(infos[1-rank])
    if infer:tr.set_spin(True);tr.set_inline_post(True)
    source=inspect.getsource(matched.one)
    a=source.index('    times={k:[]');z=source.index('    # Verify every',a)
    source=source[:a]+'    times,gpu=profile_order((c,b,h),graphs,src,events)\n'+source[z:]
    scope=dict(matched.__dict__,profile_order=trace);exec(source,scope)
    with torch.inference_mode():
        model=HSTU(CONFIGS['M']);model.action_emb[0].zero_()
        for b,h in [(1,4096),(1,14336),(8,14336)]:
            r=scope['one']('M',b,h,model,tr,infer,E)
            if infer:(out/f'M-{b}-{h}.json').write_text(json.dumps(r))
    if infer:torch.cuda.cudart().cudaProfilerStop()
    tr.destroy();torch.distributed.destroy_process_group()
if __name__=='__main__':main()
