"""Plain-run FP8 attention dispatch with CTA-private or cluster-local BF16 history tiles."""
import json
from functools import lru_cache
from pathlib import Path

from fp8_choices import parse

HERE = Path(__file__).resolve().parent

@lru_cache(maxsize=1)
def _routes():
    with (HERE/'fallbacks.json').open() as src:
        rows=json.load(src)['shapes']
    defaults={}
    waiting={}
    for row in rows:
        shape=(row['model'],row['B'],row['H'])
        defaults[shape]=row['variant']
        for tag,variant in row.get('wait_routes',{}).items():
            # Packed.matched gives basic verbs and local inputs the same tag 0.
            # Only the two unambiguous tiled publication paths can specialize.
            if tag not in ('4','5'):
                raise ValueError(f'Unknown tiled publication route {tag} at {shape}')
            waiting[(*shape,int(tag))]=variant
    return defaults,waiting

def selection():
    return _routes()[0]

def select(model,b,h,wait_mode=0):
    # Use the frozen direct producer for uncalibrated large-shape controls.
    # At small batch or short history, dual bulk loads keep BF16 local.
    fallback='asyncstage' if b>2 and h>2048 else 'direct'
    defaults,waiting=_routes()
    # Match the native attention kernel's wait-kind mask; higher bits carry
    # flags, publication width and optional queue/slot information.
    return waiting.get((model,b,h,wait_mode & 0x3f),defaults.get((model,b,h),fallback))

@lru_cache(maxsize=None)
def implementation(name):
    if name in ("asyncstage", "direct"):
        from template_loader import load
        return load("asyncstage" if name == "asyncstage" else "bulkdual")
    if name == "mathkv":
        from mathdecode import load
        return load(name)
    if name == "local-w4":
        from localdecode import load
        return load(4)
    if name in ("c8-s7-ppushqfit", "c8-s8-ppushqfit"):
        from pinned import load
        size, share, strategy, pattern = parse(name)
        return load(size, share, strategy, pattern=pattern)
    raise ValueError(f"Unknown released fallback {name!r}")

def matched_attention(q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,max_q,max_k,norm,**options):
    import torch
    b=cu_q.numel()-1
    heads,dim=q.shape[-2:]
    model={(4,128):'S',(4,256):'M',(8,256):'L'}.get((heads,dim))
    rows=128 if dim==128 else 64
    uniform=(q.shape[0]==b*1024 and k.shape[0]==b*max_k and max_k==history+1024)
    if (model and group==1 and max_q==1024 and uniform and num_targets is not None and
        history>0 and history%rows==0 and torch.cuda.get_device_properties(q.device).multi_processor_count==132):
        name=select(model,b,history,wait_mode=options.get('wait_mode',0))
    else:
        name='asyncstage'
    return implementation(name).matched_attention(q,k,v,pk,pv,cu_q,cu_k,num_targets,
                   history,group,max_q,max_k,norm,**options)
