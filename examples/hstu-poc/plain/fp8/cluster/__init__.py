"""Runtime selection of on-chip Hopper FP8 cluster decode for matched C1024 attention."""
import fcntl
from contextlib import contextmanager
from contextvars import ContextVar
import importlib.util
import os
from pathlib import Path
import sys
from functools import lru_cache

HERE=Path(__file__).resolve().parent
TEMPLATES=HERE.parent/'templates'
BUILD=Path(os.environ.get('FP8_CLUSTER_BUILD',HERE.parent/'build-v5fixed'))/'dsm'
STRATEGIES=('stripe','owner','dma','window','helper','push','store')
_STATS=ContextVar('hpoc_cluster_stats',default=0)
PATTERNS=('interleaved','early','late')

def replace(text,before,after):
    if text.count(before)!=1:
        raise RuntimeError('Cluster source anchor missing or ambiguous: '+before[:100])
    return text.replace(before,after)

def generate(dest):
    dest.mkdir(parents=True,exist_ok=True)
    old=TEMPLATES/'bulkdual'
    src={k:(old/k).read_text() for k in ('__init__.py','matched.py','prepare.py','load_tiles.inc','fp8_sm90.cuh')}
    src['fp8_sm90.cuh']=replace(src['fp8_sm90.cuh'],'int blocks, record_bytes, heads, group_shift;',
                     'int blocks, record_bytes, heads, group_shift, cluster_size, shared_eighths, cluster_method; unsigned long long* stats;')
    src['fp8_sm90.cuh']=replace(src['fp8_sm90.cuh'],'__device__ __forceinline__ void producer_sync()',
                      "struct ClusterExchange {\n  unsigned ready[2];       // Different mailboxes for K and V.\n  unsigned slots[8];       // Local copy of each rank's acquired pipeline slot.\n};\n\n__device__ __forceinline__ void producer_sync()")
    src['fp8_sm90.cuh']=replace(src['fp8_sm90.cuh'],'template<bool IsK, int Dim, int Rows, class Smem, class Params>',
                      (HERE/'shared.inc').read_text()+(HERE/'window.inc').read_text()+(HERE/'helper.inc').read_text()+(HERE/'push.inc').read_text()+'\ntemplate<bool IsK, int Dim, int Rows, class Smem, class Params>')
    # DMA uses two local completion mailboxes, reused only after all peers
    # acknowledge that their writes for the previous plane have finished.
    src['fp8_sm90.cuh']=replace(src['fp8_sm90.cuh'],'  unsigned slots[8];',
                '  unsigned store_dst[8];\n  struct Request { unsigned tag,destination,barrier; };\n  Request requests[8];\n  alignas(8) uint64_t dma_done[2];\n  unsigned dma_ack[2];\n  unsigned consumed;\n  unsigned slots[8];')
    src['fp8_sm90.cuh']=replace(src['fp8_sm90.cuh'],'// HPOC_DSM_STORE', (HERE/'store.inc').read_text())
    init=HERE/'dma_init.inc'
    if init.exists():
        src['fp8_sm90.cuh']=replace(src['fp8_sm90.cuh'],'// HPOC_DSM_DMA_INIT',init.read_text())
    dma=HERE/'dma.inc'
    if dma.exists():
        src['fp8_sm90.cuh']=replace(src['fp8_sm90.cuh'],'// HPOC_DSM_DMA_BODY',dma.read_text())
    p=src['prepare.py'].replace('_gap_bulkdual','_dsm')
    p=replace(p,'int64_t group_shift) {','int64_t group_shift, int64_t cluster_size, int64_t fraction, int64_t method, int64_t stats) {')
    p=replace(p,'int(heads), int(group_shift)};', 'int(heads), int(group_shift), int(cluster_size), int(fraction), int(method), reinterpret_cast<unsigned long long*>(stats)};')
    p=replace(p,'int group_shift) -> ()','int group_shift, int cluster_size, int fraction, int method, int stats) -> ()')
    p=replace(p,'    return dest','    from .patch_native import patch_native\n    patch_native(root, dest)\n    return dest')
    src['prepare.py']=p
    p=src['matched.py'].replace('_gap_bulkdual','_dsm')
    p=replace(p,'wait_mode=0,ready_ptr=0,seq_ptr=0,threads=128):','wait_mode=0,ready_ptr=0,seq_ptr=0,threads=128,cluster_size=2,fraction=8,method=0,stats=0):')
    p=replace(p,'group.bit_length()-1)','group.bit_length()-1,cluster_size,fraction,method,stats)')
    p=replace(p,'ops.set_wire(0,0,0,0,0,0)','ops.set_wire(0,0,0,0,0,0,0,0,0,0)')
    p=replace(p,'extra_include_paths=[str(include)','extra_include_paths=[str(attn/"override"),str(include)')
    src['matched.py']=p
    p=replace(src['load_tiles.inc'],'      if (leader) {\n        if (has_history) tile_wait(nb);','''      const auto &cw=mainloop_params.wire;
      const int native_tiles=cw.blocks*64/tile_rows;
      const int window_width=cw.cluster_method==3 ? cw.cluster_size/2 : 1;
      const int units=(native_tiles+window_width-1)/window_width;
      const int age=(native_tiles-1-nb)/window_width;
      const int fraction=cw.shared_eighths&15, pattern=cw.shared_eighths>>4;
      const int chosen=(units*fraction+7)/8;
      const bool share_this = pattern==1 ? age<chosen : pattern==2 ? age>=units-chosen :
          (((cw.cluster_method==3 ? age : nb)*5u & 7u) < unsigned(fraction));
      const bool shared_plane = has_history && fraction && share_this;
      if (shared_plane && cw.cluster_method==5) {
        if (leader) {
          tile_wait(nb);
          unsigned panel=2*(native_tiles-1-nb);
          hpoc_wire::post_push<true>(sK,pipeline_k,smem_pipe_write_k,panel,shared_storage.fp8_dsm);
          hpoc_wire::post_push<false>(sVt,pipeline_v,smem_pipe_write_v,panel+1,shared_storage.fp8_dsm);
          if(cw.stats) atomicAdd(cw.stats+2,2ull);
        }
        ++smem_pipe_write_k;
        ++smem_pipe_write_v;
        if(is_jump && it==n_masking_steps-1) nb=std::min(nb,n_block_history);
        continue;
      }
      if (leader) {
        if (has_history && !shared_plane && cw.stats) atomicAdd(cw.stats+3,2ull);
        if (has_history) tile_wait(nb);''')
    for plane,t,s in [('k','true','sK'),('v','false','sVt')]:
        oldline=f'        hpoc_wire::stage<{t}, kHeadDim, tile_rows>(mainloop_params, {s},'
        p=replace(p,oldline, f'''        if (shared_plane) {{
          if (cw.cluster_method==4) hpoc_wire::ring_consumer<{t}, kHeadDim, tile_rows>(mainloop_params, {s},
              smem_pipe_write_{plane}.index(), nb, bidb, bidh_kv, shared_storage.fp8_dsm,
              reinterpret_cast<unsigned char*>(&shared_storage));
          else if (cw.cluster_method==3) hpoc_wire::window_stage<{t}, kHeadDim, tile_rows>(mainloop_params, {s},
              smem_pipe_write_{plane}.index(), nb, bidb, bidh_kv, work_idx,
              shared_storage.smem_fp8_scratch, shared_storage.fp8_dsm);
          else hpoc_wire::dsm_stage<{t}, kHeadDim, tile_rows>(mainloop_params, {s},
              smem_pipe_write_{plane}.index(), nb, bidb, bidh_kv, work_idx,
              pipeline_{plane}.producer_get_barrier(smem_pipe_write_{plane}), shared_storage.fp8_dsm);
        }} else {oldline.lstrip()}''')
        p=replace(p,'        if (leader) {\n          cutlass::arch::ClusterTransactionBarrier::complete_transaction(\n              pipeline_'+plane,
                  '        if (leader && (!shared_plane || (cw.cluster_method==3 || cw.cluster_method==4))) {\n          cutlass::arch::ClusterTransactionBarrier::complete_transaction(\n              pipeline_'+plane)
    src['load_tiles.inc']=p.replace(', 0, TmaTransactionBytesK)',', cute::block_rank_in_cluster(), TmaTransactionBytesK)')
    src['patch_native.py']=(HERE/'patch_native.py').read_text()
    for name,code in src.items():
        path=dest/name
        if not path.exists() or path.read_text()!=code:
            path.write_text(code)

@lru_cache(maxsize=1)
def _extension():
    BUILD.mkdir(parents=True,exist_ok=True)
    with (BUILD/'source-generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        generate(BUILD)
    name='hpoc_dsm_native'
    spec=importlib.util.spec_from_file_location(name,BUILD/'__init__.py',submodule_search_locations=[str(BUILD)])
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

class Cluster:
    def __init__(self,size,fraction,strategy,pattern):
        if size not in (2,4,8) or fraction not in range(9) or strategy not in STRATEGIES or pattern not in PATTERNS:
            raise ValueError(f'Invalid DSM configuration {size, fraction, strategy}')
        self.size,self.fraction,self.strategy,self.pattern=size,fraction,strategy,pattern
    def build(self,threads=128,verbose=False):
        if threads!=128:
            raise ValueError('Cluster requires a 128-thread producer warpgroup')
        if self.strategy=='dma' and not (HERE/'dma.inc').exists():
            raise ValueError('DMA strategy source is unavailable')
        return _extension().build(threads,verbose)
    def binary_path(self,threads=128):
        return BUILD/'objects'/str(threads)/f'hpoc_wire{threads}_dsm.so'
    @contextmanager
    def telemetry(self, counters):
        """Capture separate diagnostic counts: owners, auxiliary CTAs, hits, misses, images."""
        import torch
        if not (counters.is_cuda and counters.dtype==torch.int64 and counters.is_contiguous()
                and counters.numel()>=5):
            raise ValueError('Expected a CUDA int64 tensor with five counter slots')
        token=_STATS.set(counters.data_ptr())
        try:
            yield counters
        finally:
            _STATS.reset(token)

    def matched_attention(self,q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,max_q,max_k,norm,**options):
        batch=cu_q.numel()-1
        heads,dim=q.shape[-2:]
        if (dim not in (128,256) or heads not in (4,8) or max_q!=1024 or q.shape[0]!=batch*1024
                or history<=0 or history%(64 if dim==256 else 128) or group!=1 or max_k!=history+max_q
                or k.shape[0]!=batch*max_k or num_targets is None):
            raise ValueError('DSM requires uniform 1024-candidate rows, full aligned packed history, G1')
        if self.strategy in ('helper','push') and 2*batch*heads*8>132:
            raise ValueError('Auxiliary CTA path exceeds the qualified 132-SM launch budget')
        return _extension().matched_attention(q,k,v,pk,pv,cu_q,cu_k,num_targets,history,group,max_q,max_k,norm,
                   cluster_size=self.size,fraction=self.fraction+16*PATTERNS.index(self.pattern),method=STRATEGIES.index(self.strategy),stats=_STATS.get(),**options)

@lru_cache
def load(size,shared_eighths,strategy='stripe',pattern='interleaved'):
    return Cluster(size,shared_eighths,strategy,pattern)
