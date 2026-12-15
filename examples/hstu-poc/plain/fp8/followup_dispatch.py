"""Matched FP8 producer and BF16 register quota for C1024, selected during graph capture."""
import bisect
import json
import os
from functools import lru_cache
from pathlib import Path
import onchip
from shapes import WAIT, TILE

HERE=Path(__file__).resolve().parent

def previous(model,b,h,mode=TILE):
    return onchip.select(model,b,h,WAIT[mode])

@lru_cache(maxsize=None)
def load_policy(path):
    data=json.loads(Path(path).read_text())
    return {(r['model'],r['B']):r['intervals'] for r in data['groups']}

@lru_cache(maxsize=None)
def additional_modes(path):
    if not Path(path).is_file():
        return {}
    return {(r['model'],r['B'],r['H'],r['mode']):r['route']
            for r in json.loads(Path(path).read_text())['overrides']}

def selected(model,b,h,mode=TILE,policy=None):
    if mode!=TILE:
        path=os.environ.get('FOLLOWUP_TRANSPORT_POLICY',HERE/'transport-selection.json')
        return additional_modes(str(path)).get((model,b,h,mode),previous(model,b,h,mode))
    if b not in (1,2,4,8,16,32) or not 512<=h<=32768 or h%128:
        return previous(model,b,h,mode)
    path=policy or os.environ.get('FOLLOWUP_POLICY',HERE/'selection.json')
    group=load_policy(str(path))[model,b]
    choice=group[bisect.bisect_left([r['through'] for r in group],h)]['route']
    return previous(model,b,h,mode) if choice=='previous' else choice

@lru_cache(maxsize=None)
def implementation(name):
    if name.startswith('r') and name.split('-',1)[0][1:].isdigit():
        budget,base=name.split('-',1)
        if base=='direct' and int(budget[1:]) in (48,64,72,80,96,112):
            from localdecode import load_budget
            return load_budget(int(budget[1:]))
        from registers import load_fetch
        return load_fetch(name)
    if name.startswith('bd-'):
        from boundary import load
        return load(name)
    return onchip.implementation(name)

def matched_attention(q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,max_q,max_k,norm,**options):
    import torch
    b=cu_q.numel()-1
    heads,dim=q.shape[-2:]
    model={(4,128):'S',(4,256):'M',(8,256):'L'}.get((heads,dim))
    mode=next((m for m,tag in WAIT.items() if tag==(options.get('wait_mode',0)&63)),None)
    if (model and mode and group==1 and max_q==1024 and history%128==0 and
        num_targets is not None and max_k==history+1024 and q.shape[0]==b*1024 and
        k.shape[0]==b*max_k and torch.cuda.get_device_properties(q.device).multi_processor_count==132):
        name=selected(model,b,history,mode)
        return implementation(name).matched_attention(q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,max_q,max_k,norm,**options)
    return onchip.matched_attention(q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,max_q,max_k,norm,**options)

def install(shapes=None):
    """Prepare native binaries before CUDA Graph capture and attach the follow-up to the ordinary FP8 entry point.

    Each optional shape is (model, batch, history, transport). Specifying the shapes an application
    will capture avoids loading binaries for unrelated models and transports.
    """
    import fused
    if shapes is None:
        cpu=load_policy(str(os.environ.get('FOLLOWUP_POLICY',HERE/'selection.json')))
        others=additional_modes(str(os.environ.get('FOLLOWUP_TRANSPORT_POLICY',HERE/'transport-selection.json')))
        names={z['route'] for group in cpu.values() for z in group if z['route']!='previous'}
        prior_defaults,prior_modes=onchip._routes()
        names.update((*others.values(),*prior_defaults.values(),*prior_modes.values(),'direct','asyncstage'))
    else:
        names={selected(model,b,h,mode) for model,b,h,mode in shapes}
    for name in sorted(names):
        implementation(name).build(128)
    fused.matched_attention=matched_attention
