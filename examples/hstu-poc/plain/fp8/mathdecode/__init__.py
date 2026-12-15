"""FP8-only work shared by the existing producer/consumer warpgroups at native 24/240 registers."""
import fcntl
import importlib.util
from functools import lru_cache
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from cluster import TEMPLATES, replace
HERE=Path(__file__).resolve().parent

def adapt(name,stage):
    base=TEMPLATES/'bulkdual'
    files={p.name:p.read_text() for p in base.iterdir() if p.suffix in ('.py','.inc','.cuh')}
    for key in ('prepare.py','matched.py'):
        files[key]=replace(files[key],'hpoc_wire{threads}_gap_bulkdual','hpoc_wire{threads}_'+name)
    # Independent fallback for an unassigned K or V plane (and boundary tiles).
    header=(TEMPLATES/'bulkstage/fp8_sm90.cuh').read_text()
    anchor='template<bool IsK, int Dim, int Rows, class Smem, class Params>'
    impl=(HERE/'convert.inc').read_text()
    if name=='mathvec': impl+=(HERE/'vector.inc').read_text()
    files['fp8_sm90.cuh']=replace(header,anchor,impl+'\n'+anchor)
    patch=["    mainfile=root/'mainloop_fwd_sm90_tma_gmma_ws.hpp'",'    text=mainfile.read_text()',
           "    start=text.index('      auto fwd_step = [&](int n_block_valid, int masking_step) {\\n        int n_block = !Is_arbitrary ? n_block_valid')", "    stop=text.index('    for (int i = 0; i < size(tOrO);',start)", '    consumer=text[start:stop]']
    half='true' if name=='mathhalf' else 'false'
    prefix='vec_' if name=='mathvec' else ''
    body=files['load_tiles.inc']
    for is_k,plane,actor in [('true','k','sK'),('false','v','sVt')]:
        if name=='mathk' and plane=='v' or name=='mathv' and plane=='k': continue
        anchor='      if (decode) {\n        hpoc_wire::producer_sync();\n        hpoc_wire::stage<'+is_k+', kHeadDim, tile_rows>'
        supply=f'''      if (has_history && (nb+1)*tile_rows<=kv_hist_len && mainloop_params.wire.group_shift==0) {{
        hpoc_wire::producer_sync();
        hpoc_wire::{prefix}supply<{is_k},{half},kHeadDim,tile_rows>(mainloop_params,{actor},smem_pipe_write_{plane}.index(),
            nb,bidb,bidh_kv,shared_storage.smem_fp8_scratch,pipeline_{plane}.producer_get_barrier(smem_pipe_write_{plane}));
      }} else if (decode) {{\n        hpoc_wire::producer_sync();\n        hpoc_wire::stage<{is_k}, kHeadDim, tile_rows>'''
        body=replace(body,anchor,supply)
        wait=f'        consumer_wait(pipeline_{plane}, smem_pipe_read_{plane});'
        exp=wait+f'''\n        if ((n_block+1)*kBlockN<=actual_seqlen_h && mainloop_params.wire.group_shift==0) {{
          static_assert(NumMmaThreads==256 && !IntraWGOverlap);
          hpoc_wire::{prefix}expand<{is_k},{half},Ktraits::kHeadDim,kBlockN>({actor},smem_pipe_read_{plane}.index(),
              shared_storage.smem_fp8_scratch,thread_idx);
        }}'''
        patch += [f'    assert consumer.count({wait!r})==1',f'    consumer=consumer.replace({wait!r},{exp!r})']
    files['load_tiles.inc']=body
    patch+=['    mainfile.write_text(text[:start]+consumer+text[stop:])','    return dest']
    files['prepare.py']=replace(files['prepare.py'],'    return dest','\n'.join(patch))
    for n,s in files.items(): (stage/n).write_text(s)

@lru_cache(maxsize=None)
def load(name):
    if name not in ('mathhalf','mathkv','mathk','mathv','mathvec'): raise ValueError(name)
    dest=Path(os.environ.get('FP8_CLUSTER_ROOT',HERE.parent))/'build-math'/name
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'source.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with TemporaryDirectory(dir=dest) as tmp:
            stage=Path(tmp);adapt(name,stage)
            for p in stage.iterdir():
                target=dest/p.name
                if not target.is_file() or p.read_bytes()!=target.read_bytes(): os.replace(p,target)
    key='hpoc_native_'+name
    spec=importlib.util.spec_from_file_location(key,dest/'__init__.py',submodule_search_locations=[str(dest)])
    mod=importlib.util.module_from_spec(spec);sys.modules[key]=mod;spec.loader.exec_module(mod)
    mod.binary_path=lambda threads=128: dest/'objects'/str(threads)/f'hpoc_wire{threads}_{name}.so'
    native_build=mod.build
    def build(threads=128,verbose=False):
        if threads!=128: raise ValueError('The consumer-assisted kernel has a 128-thread producer')
        return native_build(threads,verbose)
    mod.build=build
    original=mod.matched_attention
    def matched(q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,max_q,max_k,norm,**options):
        rows=64 if q.shape[-1]==256 else 128
        if (options.get('threads',128)!=128 or num_targets is None or group!=1 or history<=0 or history%rows
                or max_q!=1024 or q.shape[0]!=(cu_q.numel()-1)*max_q or max_k!=history+max_q
                or k.shape[0]!=(cu_q.numel()-1)*max_k):
            raise ValueError('Consumer-assisted FP8 requires matched C1024 G1 full native history tiles')
        return original(q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,max_q,max_k,norm,**options)
    mod.matched_attention=matched
    return mod
