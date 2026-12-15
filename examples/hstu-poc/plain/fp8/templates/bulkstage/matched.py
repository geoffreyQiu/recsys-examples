"""Native matched BF16 HSTU consumers and fused FP8 history staging."""
import math
import os
from pathlib import Path

from .prepare import prepare, DEFAULT, HERE

_ops = {}
def build(threads=128, verbose=False):
    import fcntl
    import torch
    from torch.utils.cpp_extension import load
    if threads in _ops:
        return _ops[threads]
    if threads not in (32, 128):
        raise ValueError('decode threads must be 32 or 128')
    path = Path(HERE / 'objects') / str(threads)
    path.mkdir(parents=True, exist_ok=True)
    ns = f'hpoc_wire{threads}_gap_bulkstage'
    with (path / 'source.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # The standalone library can be reused across hundreds of short-lived
        # benchmarking processes. Build changes are content-detected.
        import hashlib
        base = Path(os.environ.get('HPOC_FP8_BASE', DEFAULT)) / 'attn'
        digest = hashlib.sha256()
        for p in sorted(base.rglob('*')) + sorted(HERE.glob('*')):
            if p.is_file() and p.suffix in ('.hpp','.h','.cpp','.cu','.cuh','.inc','.py'):
                digest.update(p.read_bytes())
        signature = digest.hexdigest()
        stamp = path / 'signature'
        if (path / (ns+'.so')).is_file() and stamp.exists() and stamp.read_text()==signature:
            torch.ops.load_library(str(path/(ns+'.so')))
        else:
            attn = prepare(path, threads)
            include = Path(os.environ['HPOC_CUTLASS'])/'include'
            features = ['-DHSTU_DISABLE_'+k for k in ('BACKWARD','DETERMINISTIC','LOCAL','CONTEXT','ARBITRARY','RAB','DRAB','FP16','FP8','HDIM32','HDIM64','86OR89','120')]
            features += ['-DHSTU_ARBITRARY_NFUNC=0', f'-DHPOC_DECODE_THREADS={threads}']
            cc = ['-O3','-std=c++17','-fvisibility=hidden'] + features
            cu = ['-O3','-std=c++17','--expt-relaxed-constexpr','--expt-extended-lambda','--use_fast_math','-DNDEBUG','-lineinfo','-gencode','arch=compute_90a,code=sm_90a','-Xcompiler','-fvisibility=hidden'] + features
            cu += ['-U__CUDA_NO_'+k+'__' for k in ('HALF_OPERATORS','HALF_CONVERSIONS','BFLOAT16_OPERATORS','BFLOAT16_CONVERSIONS','BFLOAT162_OPERATORS','BFLOAT162_CONVERSIONS')]
            sources = [attn/'hstu_hopper'/'hstu_ops_gpu.cpp'] + sorted((attn/'instantiations').glob('*_causal_target_sm90.cu'))
            os.environ.setdefault('MAX_JOBS','3')
            load(name=ns, sources=list(map(str,sources)), extra_include_paths=[str(include),str(attn/'hstu_hopper'),os.path.join(os.environ.get('CUDA_HOME','/usr/local/cuda'),'include','cccl')], extra_cflags=cc,extra_cuda_cflags=cu,extra_ldflags=['-lcuda'],build_directory=str(path),is_python_module=False,verbose=verbose)
            stamp.write_text(signature)
    _ops[threads]=getattr(torch.ops,ns)
    return _ops[threads]

def matched_attention(q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,max_q,max_k,norm,*,
                      wait_mode=0,ready_ptr=0,seq_ptr=0,threads=128):
    import torch
    heads, dim = q.shape[-2:]
    blocks = (history+63)//64
    if group not in (1,2,4,8,16,32,64):
        raise ValueError('unsupported scale group')
    shape = (cu_q.numel()-1,blocks,heads*(64*dim+4*(64//group)))
    if not all(t.dtype==torch.uint8 and t.device==q.device and t.is_contiguous() and tuple(t.shape)==shape for t in (pk,pv)):
        raise ValueError(f'expected packed KV {shape} on {q.device}')
    if q.dtype!=torch.bfloat16 or dim not in (128,256) or not q.is_cuda:
        raise ValueError('expected Hopper BF16 computation, head dimension 128 or 256')
    ops=build(threads)
    ops.set_wire(pk.data_ptr(),pv.data_ptr(),blocks,shape[-1],heads,group.bit_length()-1)
    ops.set_kv_wait(ready_ptr,seq_ptr,wait_mode,False,0)
    try:
        out,_=ops.hstu_varlen_fwd_90(q,k,v,cu_q,cu_k,None,None,max_q,max_k,norm,None,num_targets,1,-1,0,1/math.sqrt(dim),None,None,-1,0)
    finally:
        ops.set_kv_wait(0,0,0,False,0)
        ops.set_wire(0,0,0,0,0,0)
    return out
