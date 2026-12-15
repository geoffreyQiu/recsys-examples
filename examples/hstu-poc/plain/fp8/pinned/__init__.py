"""Compile-time specialization of the size, DSM fraction, placement and algorithm."""
import fcntl
import importlib.util
import os
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from functools import lru_cache
from pathlib import Path
import sys

from cluster import Cluster, PATTERNS, STRATEGIES, _STATS, generate, replace

HERE=Path(__file__).resolve().parent
BUILD=Path(os.environ.get('FP8_PINNED_BUILD',HERE.parent/'build-v6'))

def base_method(strategy):
    base=strategy.removesuffix('32')
    return 'push' if base in ('pushq','push3','pushfit','pushqfit','blend') else base

@lru_cache(maxsize=None)
def backend(size,fraction,strategy,pattern):
    name=f'pc{size}s{fraction}{strategy}{pattern}'
    dest=BUILD/name
    dest.mkdir(parents=True,exist_ok=True)
    method=STRATEGIES.index(base_method(strategy))
    share=fraction+16*PATTERNS.index(pattern)
    with (dest/'source-generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        # Stage the fully specialized sources before exposing any of them to
        # other builders in this shared Lustre directory. In particular never
        # publish the generic namespace into an existing pinned package.
        with TemporaryDirectory(dir=dest, prefix='.source-') as tmp:
            staged=Path(tmp)
            generate(staged)
            for fn in ('matched.py','prepare.py'):
                q=staged/fn
                code=replace(q.read_text(), 'hpoc_wire{threads}_dsm', 'hpoc_wire{threads}_'+name)
                if fn=='prepare.py':
                    switches=(size,share,method,strategy in ('pushq','pushqfit'),strategy.endswith('32'),
                              strategy=='push3',strategy=='blend',strategy in ('pushfit','pushqfit'))
                    call=', '.join(map(str,switches))
                    code=replace(code,'    patch_native(root, dest)',
                                 f'    patch_native(root, dest)\n    from .lower import specialize\n    specialize(root, {call})')
                q.write_text(code)
            files=['lower.py']
            if strategy=='blend': files.append('blend.py')
            if strategy in ('pushq','pushqfit'): files.append('pushq.inc')
            if strategy in ('pushfit','pushqfit'): files.append('onewave.py')
            for filename in files:
                (staged/filename).write_bytes((HERE/filename).read_bytes())
            for generated in staged.iterdir():
                target=dest/generated.name
                if not target.is_file() or generated.read_bytes()!=target.read_bytes():
                    os.replace(generated,target)
    key='hpoc_'+name
    spec=importlib.util.spec_from_file_location(key,dest/'__init__.py',submodule_search_locations=[str(dest)])
    module=importlib.util.module_from_spec(spec)
    sys.modules[key]=module
    spec.loader.exec_module(module)
    if strategy.endswith('32'):
        from localdecode import validate_register_pool
        module.binary_path=lambda threads=128: dest/'objects'/str(threads)/f'hpoc_wire{threads}_{name}.so'
        validate_register_pool(module,32,232)
        sys.modules[key+'.matched'].build=module.build
    return module

class Pinned(Cluster):
    def __init__(self,size,fraction,strategy,pattern):
        if strategy in ('pushfit','pushqfit'):
            allowed=(6,7,8) if strategy=='pushqfit' else (8,)
            if size!=8 or fraction not in allowed or pattern!='interleaved':
                raise ValueError(f'{strategy} requires C8, interleaving, and one of these shares: {allowed}')
        if strategy=='blend' and (fraction not in range(1,8) or pattern!='interleaved'):
            raise ValueError('The within-plane byte fraction must be 1..7 eighths')
        if strategy=='push3' and size not in (4,8):
            raise ValueError('Three-auxiliary-CTA groups require a cluster of 4 or 8')
        super().__init__(size,fraction,base_method(strategy),pattern)
        self.strategy=strategy

    @contextmanager
    def telemetry(self,counters):
        if self.strategy not in ('pushfit','pushqfit'):
            with super().telemetry(counters): yield counters
            return
        import torch
        if counters.dtype!=torch.int64 or not counters.is_cuda or counters.numel()<5:
            raise ValueError('Expected five CUDA int64 counters')
        extended=torch.zeros(5+2*15,device=counters.device,dtype=torch.int64)
        with super().telemetry(extended): yield counters
        counters.flatten()[:5].copy_(extended[:5])
        self.cluster_intervals_ns=extended[5:].reshape(15,2).cpu().tolist()

    def build(self,threads=128,verbose=False):
        if threads!=128:
            raise ValueError('Matched DSM uses a 128-lane native producer')
        return backend(self.size,self.fraction,self.strategy,self.pattern).build(threads,verbose)

    def binary_path(self,threads=128):
        name=f'pc{self.size}s{self.fraction}{self.strategy}{self.pattern}'
        return BUILD/name/'objects'/str(threads)/f'hpoc_wire{threads}_{name}.so'

    def matched_attention(self,q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,max_q,max_k,norm,**options):
        batch=cu_q.numel()-1
        heads,dim=q.shape[-2:]
        if (dim not in (128,256) or heads not in (4,8) or max_q!=1024 or q.shape[0]!=batch*1024
                or history<=0 or history%(64 if dim==256 else 128) or group!=1 or max_k!=history+max_q
                or k.shape[0]!=batch*max_k or num_targets is None):
            raise ValueError('Pinned DSM requires uniform C1024, full tile-aligned history and G1')
        if self.strategy in ('pushfit','pushqfit') and (batch!=1 or heads!=4):
            raise ValueError('The 15-cluster geometry is qualified only for S/M B1')
        ratio=4 if self.strategy=='push3' else 2
        if base_method(self.strategy) in ('helper','push') and ratio*batch*heads*8>132:
            raise ValueError('Pinned auxiliary path exceeds the 132-SM budget')
        module=backend(self.size,self.fraction,self.strategy,self.pattern)
        return module.matched_attention(q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,max_q,max_k,norm,
                cluster_size=self.size,fraction=self.fraction+16*PATTERNS.index(self.pattern),
                method=STRATEGIES.index(base_method(self.strategy)),stats=_STATS.get(),**options)

@lru_cache
def load(size,shared_eighths,strategy,pattern='interleaved'):
    if strategy not in ('pstore','pstripe','ppush','ppushq','ppush3','ppushfit','ppushqfit','powner','pwindow','pstripe32','pstore32','ppush32','pblend'):
        raise ValueError('Expected a pinned algorithm name')
    return Pinned(size,shared_eighths,strategy[1:],pattern)
