"""Exercise the exact native attention signatures and frozen policies in a real request graph."""
import ast
import inspect
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
import physical
import patch
import banks
from boundary import plan
from cluster import STRATEGIES, PATTERNS

ROUTES={'c8-s8-ppushqfit':'pc8s8pushqfitinterleaved','r80-c8-s8-ppushqfit':'j80pc8s8pushqfitinterleaved','r64-bd-fitm-64-tailkeep':'bdqfitmr64'}
ROOT=Path(__file__).resolve().parent
CAPTURE=os.environ['PHASE_CAPTURE']=='1'
OUT=Path(os.environ['PHASE_OUT'])
session={}

class Native:
    """Use the cached final kernel directly, or its private source-identical instrumented derivative."""
    def __init__(self, route):
        self.name=ROUTES[route]
        self.base=patch.ORIGINAL[self.name]
        ns='hpoc_wire128_'+self.name
        self.path=self.base/'objects/128'/(ns+'.so')
        if CAPTURE:
            ns+='_phase'
            self.path=ROOT/'build'/self.name/(ns+'.so')
        torch.ops.load_library(str(self.path))
        self.ops=getattr(torch.ops,ns)
        # The byte-layout / launch wrapper comes verbatim from the recorded release.
        source=(self.base/'matched.py').read_text()
        fn=next(node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name=='matched_attention')
        env={'build':self.build,'math':math}
        exec(compile(ast.get_source_segment(source,fn),str(self.base/'matched.py'),'exec'),env)
        self.leaf=env['matched_attention']

    def build(self,threads=128,verbose=False):
        assert threads==128
        return self.ops
    def binary_path(self,threads=128):
        return self.path
    def matched_attention(self,q,k,v,pk,pv,cuq,cuk,targets,h,g,qmax,kmax,norm,**opts):
        assert g==1 and qmax==1024 and cuq.numel()==2 and q.shape[0]==1024 and kmax==h+1024
        frac=8+16*PATTERNS.index('interleaved')
        if self.name=='bdqfitmr64':
            frac=plan('bd-fitm-64-tailkeep',h,64).mask
        stats=0
        if CAPTURE and torch.cuda.is_current_stream_capturing():
            i=session['next']
            session['next']+=1
            stats=session['buffer'][i].data_ptr()
        return self.leaf(q,k,v,pk,pv,cuq,cuk,targets,h,g,qmax,kmax,norm,**opts,
                         cluster_size=8,fraction=frac,method=STRATEGIES.index('push'),stats=stats)

def save(g,pre,post,model,verified):
    if not CAPTURE:return
    buf=session['buffer']; cfg=session['cfg']; history=session['h']; shape=session['shape']
    if session['next']!=cfg.layers:raise RuntimeError('Missing captured layers')
    rows=[]
    for i,cluster in enumerate((15,0,7,14,14,7,0,15)):
        seq=8800+i
        buf.zero_();buf[:,40].fill_(cluster)
        torch.cuda.synchronize()
        e0,e1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start=time.perf_counter_ns()
        e0.record();pre(seq);g.replay();post(seq);e1.record()
        while not e1.query():pass
        host_us=(time.perf_counter_ns()-start)/1000
        host=buf.cpu().numpy()
        if (host[:,patch.HEAD:patch.HEAD+patch.CTAS*patch.META].reshape((cfg.layers,patch.CTAS,patch.META))[:,:,0]==0).any():
            raise ValueError('A CTA did not report an SM')
        np.savez_compressed(OUT/f'{shape}-r{i}.npz',trace=host,cluster=cluster,history=history,rep=i)
        rows.append(dict(rep=i,cluster=cluster,sequence=seq,host_us=host_us,gpu_us=e0.elapsed_time(e1)*1000,
                         score_sha256=physical.digest(model.probe_output.detach()),scores=model.probe_output.numel()))
    if [r['score_sha256'] for r in rows]!=verified:
        raise ValueError('An instruction trace replay failed its independent per-bank BF16 oracle')
    (OUT/f'{shape}-samples.json').write_text(json.dumps(rows,indent=2))
    print('phase-samples',shape,rows,flush=True)

def traced_cell():
    src=inspect.getsource(physical.grid.run_cell)
    src=patch.sub(src,'    res["score_count"] = scores.numel()', '''    res["score_count"] = scores.numel()
    if args.verify_banks:
        res["reference_digests"]=verify_rotating(g,pre,post,src,model,items,b,scores)
    save(g,pre,post,model,res['reference_digests'])''')
    env={**physical.grid.__dict__,'verify_rotating':banks.verify,'save':save}
    exec(compile(src,'<native attention observations with untimed saves>','exec'),env)
    def cell(model,cfg,mode,hist,cand,args,extra):
        args.verify_banks=True
        modelname=sys_orig_model
        session.update(cfg=cfg,h=hist[0],shape=f'{modelname}-h{hist[0]}',next=0)
        if CAPTURE:
            session['buffer']=torch.zeros((cfg.layers,patch.WIDTH),device='cuda',dtype=torch.int64)
            session['buffer'][:,40].fill_(15)
        return env['run_cell'](model,cfg,mode,hist,cand,args,extra)
    return cell

if __name__=='__main__':
    sys_orig_model=sys.argv[1]
    physical.policy.implementation=lru_cache(None)(Native)
    physical.oracle_cell=traced_cell
    physical.main()
