"""Reverse experiment order using the SAME captured graphs, inputs, GPU, and remote KV contents."""
import ctypes
import inspect
import json
import os
from pathlib import Path
import statistics as st
import threading
import time
import torch
import matched
from hstu_poc import dist as hd
from hstu_poc.ext import ext
from hstu_poc.model import HSTU,CONFIGS

stats={}
F='verbs.t4s.tile'
class ClockSamples:
    def __init__(self):
        self.data=[]
        self.stop=threading.Event()
        self.lib=ctypes.CDLL('libnvidia-ml.so.1');assert self.lib.nvmlInit_v2()==0
        self.gpu=ctypes.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(self.gpu))==0
        uuid=ctypes.create_string_buffer(96)
        assert self.lib.nvmlDeviceGetUUID(self.gpu,uuid,96)==0
        assert uuid.value.decode().removeprefix('GPU-').lower()==str(torch.cuda.get_device_properties(0).uuid).lower()
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    def run(self):
        while not self.stop.wait(.027):
            clk=ctypes.c_uint();power=ctypes.c_uint()
            if self.lib.nvmlDeviceGetClockInfo(self.gpu,1,ctypes.byref(clk))==0 and self.lib.nvmlDeviceGetPowerUsage(self.gpu,ctypes.byref(power))==0:
                self.data.append((time.perf_counter_ns(),clk.value,power.value))
    def finish(self):
        self.stop.set();self.thread.join()
        self.lib.nvmlShutdown()

def run_orders(graphs,src,events):
    seq=0;stats.clear()
    def trial(name):
        nonlocal seq
        start,end=events[name]
        t=time.perf_counter_ns();start.record()
        if name==F:seq+=1;src.pre_replay(seq)
        p=time.perf_counter_ns();graphs[name].replay();g=time.perf_counter_ns()
        if name==F:src.post_replay(seq)
        z=time.perf_counter_ns();end.record()
        while not end.query():pass
        finish=time.perf_counter_ns()
        return [(finish-t)/1e3,start.elapsed_time(end)*1000,(p-t)/1e3,(g-p)/1e3,(z-g)/1e3,(finish-z)/1e3]
    names=['recompute','local',F]
    # All graphs and memory buffers remain live between both blocks and both alternating blocks.
    for label,order,rotate in [('blocked_a',names,False),('rotate_a',names,True),('rotate_b',list(reversed(names)),True),('blocked_b',list(reversed(names)),False)]:
        rows={n:[] for n in names}; ranges={}
        for pool in ([order] if rotate else [[n] for n in order]):
            start=time.perf_counter()
            ins=0
            while ins<3 or time.perf_counter()-start<.30:
                for n in pool:trial(n)
                ins+=1
            start=time.perf_counter_ns();i=0
            while i<8 or (time.perf_counter_ns()-start)<350000000:
                # Match the existing semantic control which cycles and reverses arm order.
                seqnames=pool[i%len(pool):]+pool[:i%len(pool)]
                if (i//len(pool))%2:seqnames=list(reversed(seqnames))
                for n in seqnames:rows[n].append(trial(n))
                i+=1
            stop=time.perf_counter_ns()
            ck=[(hz,w) for t,hz,w in clocks.data if start<=t<=stop]
            for n in pool:ranges[n]={'sm_mhz':[a for a,b in ck],'power_mw':[b for a,b in ck]}
        stats[label]={'samples':rows,'telemetry':ranges}
    sample=stats['rotate_a']['samples']
    return {k:[v[0] for v in vs] for k,vs in sample.items()}, {k:[v[1] for v in vs] for k,vs in sample.items()}

def one_function():
    source=inspect.getsource(matched.one)
    a=source.index('    times={k:[]');b=source.index('    # Verify every',a)
    source=source[:a]+'    times,gpu=run_orders(graphs,src,events)\n'+source[b:]
    env=dict(matched.__dict__,run_orders=run_orders);exec(source,env)
    return env['one']

def main():
    global clocks
    rank,world,idx=hd.init();assert world==2 and idx==0
    root=Path(os.environ['SOL_STUDY']);out=root/'order';out.mkdir(exist_ok=True)
    infer=rank==0;worker=one_function()
    E=ext()
    tr=E.VerbsKV('mlx5_0',(12 if infer else 40)*2**30,infer,4,64,0,48)
    infos=hd.gather(tr.local_info());tr.connect(infos[1-rank])
    if infer:
        tr.set_spin(True);tr.set_inline_post(True);clocks=ClockSamples()
    seed={
        ('S',1):[512,3072,8192,9984,10240,10496,10752,12288],
        ('S',2):[1024,12288],('S',4):[512,12288],
        ('S',8):[12288,12800,13056,13312,14336,14848,15360,16384],
        ('M',1):[1536,4096,12288,13056,13312,13568,14336,16384,17152,18432,20480],
        ('M',8):[4096,13824,14080,14336,15872,16384,16896,18432],
        ('L',1):[1024,8192,8448,8704,8960,10240,10752,11264,12288,14336],
        ('L',4):[512],('L',8):[512,9216,9472,9984,10240,10752,11264,11776,12288,14336]}
    prev=None
    with torch.inference_mode():
        for (c,b),base in seed.items():
            if c!=prev:model=HSTU(CONFIGS[c]);model.action_emb[0].zero_();prev=c
            pending=list(base);seen={}
            while pending:
                h=pending.pop(0);p=out/f'{c}-{b}-{h}.json.gz'
                exists=hd.bcast(p.exists() if infer else None)
                if not exists:
                    rec=worker(c,b,h,model,tr,infer,E)
                    if infer:
                        import gzip
                        rec['blocks']=dict(stats)
                        tmp=p.with_suffix('.tmp')
                        with gzip.open(tmp,'wt',compresslevel=2) as f:json.dump(rec,f,separators=(',',':'))
                        tmp.replace(p)
                if infer:
                    import gzip
                    rec=json.load(gzip.open(p))
                    def gap(kind):
                        vals=[]
                        for lbl,block in rec['blocks'].items():
                            if not lbl.startswith(kind):continue
                            med=lambda m:st.median(x[0] for x in block['samples'][m])
                            vals.append(med(F)-med('recompute'))
                        return st.mean(vals)
                    seen[h]=gap('blocked'),gap('rotate')
                    print('order',c,b,h,*(round(x,1) for x in seen[h]),flush=True)
                    if not pending and b in (1,8):
                        extra=set()
                        for j in range(2):
                            v=sorted((h1,g[j]) for h1,g in seen.items() if h1>=4096)
                            for (x,y),(z,w) in zip(v,v[1:]):
                                if y>0 and w<=0 and z-x>256:
                                    mid=256*round((x+z)/512)
                                    if x<mid<z:extra.add(mid)
                        pending=sorted(extra-set(seen))
                pending=hd.bcast(pending if infer else None)
    if infer:
        clocks.finish()
        plan=json.loads((root/'plan.json').read_text())
        known={tuple(v) for p in ('all','focus','fine') for v in plan[p]}
        measured=set()
        for path in out.glob('*.json.gz'):
            c,b,h=path.name.split('.')[0].split('-')
            measured.add((c,int(b),int(h)))
        (root/'order-shapes.json').write_text(json.dumps(sorted(measured))+'\n')
        (root/'extra-order.json').write_text(json.dumps(sorted(measured-known))+'\n')
    hd.barrier()
    tr.destroy()
    torch.distributed.destroy_process_group()
if __name__=='__main__':
    main()
    os.execl('/bin/bash','bash','-ec','python campaign.py verbs.t4s.tile order-extra && exec bash step.sh verbs.t4s.tile order-kernels')
