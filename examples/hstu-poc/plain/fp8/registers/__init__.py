"""Matched Hopper register budgets for private and cluster-local FP8 and native BF16."""
import fcntl
import importlib.util
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get('FP8_FOLLOWUP_BUILD', ROOT/'build'))/'registers'
CAPS = (24,32,48,64,72,80,88,96,104,112,120,128)


def quotas(base, producer):
    if producer not in CAPS:
        raise ValueError(f'Unsupported producer cap {producer}')
    wide = base == 'local-w4'
    return (producer, 256-producer if wide else (240 if producer==24 else ((504-producer)//16)*8))


def parse_route(name):
    match = re.fullmatch(r'r(\d+)-(.+)', name)
    base, producer = (match.group(2), int(match.group(1))) if match else (name, 24)
    return (base, *quotas(base, producer))


def patch_native_source(root, producer):
    """Apply the common register pair after generation of the matched BF16/FP8 Hopper kernel."""
    if producer == 24:
        return
    p,c = quotas('direct',producer)
    path = Path(root)/'hstu_fwd_kernel.h'
    code = once(path.read_text(),'warpgroup_reg_dealloc<Ktraits::kNWarps == 12 ? 24 : 32>()',
                f'warpgroup_reg_dealloc<{p}>()')
    path.write_text(once(code,'warpgroup_reg_alloc<Ktraits::kNWarps == 12 ? 240 : 160>()',
                         f'warpgroup_reg_alloc<{c}>()'))


@lru_cache(None)
def load_bf16(producer, consumer):
    from localdecode import load_native_bf16, validate_register_pool
    if (producer,consumer)==(24,232):
        return load_native_bf16(24,'thin232')
    if producer in (24,32,48,64,72,80,96,112) and (producer,consumer)==quotas('direct',producer):
        return load_native_bf16(producer)
    if (producer,consumer) not in (quotas('local-w4',producer),quotas('direct',producer)):
        raise ValueError(f'Unqualified BF16 register pair {(producer,consumer)}')
    matched=load_native_bf16(24)
    root=matched.binary_path(128).parents[2]
    files=sources(root)
    name=f'jointbf{producer}m{consumer}'
    rename(files,'bfreg24',name)
    f='prepare.py'
    files[f]=once(files[f],"'warpgroup_reg_dealloc<24>()'","'warpgroup_reg_dealloc<%d>()'"%producer)
    files[f]=once(files[f],"'warpgroup_reg_alloc<240>()'","'warpgroup_reg_alloc<%d>()'"%consumer)
    mod=materialize(name,files)
    return validate_register_pool(mod,producer,consumer)


def sources(root):
    return {p.name:p.read_text() for p in root.iterdir() if p.is_file() and p.suffix in ('.py','.inc','.cuh')}


def once(s, old, new):
    if s.count(old)!=1:
        raise ValueError(f'Unexpected CUDA source around {old}')
    return s.replace(old,new)


def rename(files, old, new):
    for path in ('matched.py','prepare.py'):
        files[path]=once(files[path],'hpoc_wire{threads}_'+old,'hpoc_wire{threads}_'+new)


def materialize(name, files):
    root=BUILD/name
    root.mkdir(parents=True,exist_ok=True)
    with (root/'generate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for filename,content in files.items():
            dest=root/filename
            if not dest.exists() or dest.read_text()!=content:
                tmp=dest.with_suffix('.writing')
                tmp.write_text(content);tmp.replace(dest)
    package='hpoc_followup_'+name
    spec=importlib.util.spec_from_file_location(package,root/'__init__.py',submodule_search_locations=[str(root)])
    mod=importlib.util.module_from_spec(spec)
    sys.modules[package]=mod
    spec.loader.exec_module(mod)
    mod.binary_path=lambda threads=128:root/'objects'/str(threads)/f'hpoc_wire{threads}_{name}.so'
    return mod


@lru_cache(None)
def load_fetch(name):
    base,p,c=parse_route(name)
    import onchip
    if base.startswith('bd-'):
        import boundary
        return boundary.load(base, reg=p)
    if p==24:return onchip.implementation(base)
    if base=='direct' and p in (48,64,72,80,96,112):
        from localdecode import load_budget
        return load_budget(p)
    if base=='local-w4' and p in (32,48,64,80,96):
        from localdecode import load_wide_budget
        return load_wide_budget(p)
    module=onchip.implementation(base)
    if base in ('mathkv','local-w4'):
        root=module.binary_path(128).parents[2]
    elif base in ('c8-s8-ppushqfit','c8-s7-ppushqfit','c8-s8-ppushq'):
        from pinned import backend
        backend(module.size,module.fraction,module.strategy,module.pattern)
        root=module.binary_path(128).parents[2]
    else:
        raise ValueError(f'Unknown retuned FP8 producer family {base}')
    files=sources(root)
    old=root.name
    name=f'j{p}{old}'
    rename(files,old,name)
    edits=f"""    edit('hstu_fwd_kernel.h','warpgroup_reg_dealloc<Ktraits::kNWarps == 12 ? 24 : 32>()','warpgroup_reg_dealloc<{p}>()')
    edit('hstu_fwd_kernel.h','warpgroup_reg_alloc<Ktraits::kNWarps == 12 ? 240 : 160>()','warpgroup_reg_alloc<{c}>()')
"""
    if base=='local-w4':
        edits=edits.replace("Ktraits::kNWarps == 12 ? 240 : 160","232")
    files['prepare.py']=once(files['prepare.py'],'    return dest',edits+'    return dest')
    built=materialize(name,files)
    from localdecode import validate_register_pool
    built=validate_register_pool(built,p,c,wide=base=='local-w4')
    impl=built.matched_attention
    if base not in ('mathkv','local-w4'):
        from cluster import STRATEGIES,PATTERNS,_STATS
        def matched(q,k,v,pk,pv,cuq,cuk,targets,history,group,maxq,maxk,norm,**kw):
            b=cuq.numel()-1; heads,dim=q.shape[-2:]
            if (group!=1 or maxq!=1024 or q.shape[0]!=b*1024 or history<=0 or history%(128 if dim==128 else 64)
                    or maxk!=history+maxq or k.shape[0]!=b*maxk or targets is None or
                    (module.strategy=='pushqfit' and (b!=1 or heads!=4)) or 2*b*heads*8>132):
                raise ValueError('Unqualified queued DSM shape')
            return impl(q,k,v,pk,pv,cuq,cuk,targets,history,group,maxq,maxk,norm,
                        cluster_size=module.size,fraction=module.fraction+16*PATTERNS.index(module.pattern),
                        method=STRATEGIES.index('push'),stats=_STATS.get(),**kw)
        built.matched_attention=matched
    return built
