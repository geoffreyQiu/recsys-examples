"""Trace copies of the selected native BF16 recompute kernels for the six C1024 cases."""
from pathlib import Path
import argparse
import shutil
import hashlib

P=Path('/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma')
BASE=P/'work/fp8-cluster/build'
CTAS, META, HEAD, TILES = 132, 12, 16, 64
OPS=['producer_K_acquire','producer_K_TMA_issue','producer_V_acquire','producer_V_TMA_issue',
     'consumer_K_wait','WG_schedule','QK_issue','QK_retire','mask_SiLU_cast','consumer_V_wait','PV_issue','PV_retire']
SIZE=HEAD+CTAS*META+3*TILES*len(OPS)*2
MODES={'detail':1,'sparse':2}
def one(src,orig,new):
    if src.count(orig)!=1:raise RuntimeError((src.count(orig),orig))
    return src.replace(orig,new)
def part(src,left,right,fn):
    i=src.index(left);j=src.index(right,i+len(left))
    return src[:i]+fn(src[i:j])+src[j:]
def generate(target,cap,kind):
    source=BASE/f'bfreg{cap}/objects/128'; ns=f'hpoc_wire128_bfreg{cap}'
    dest=target/f'{kind}{cap}';dest.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source/'attn',dest/'attn',dirs_exist_ok=True)
    updated=ns+'_recompute_'+kind
    d=dest/'attn/hstu_hopper'
    f=d/'hstu_ops_gpu.cpp';f.write_text(f.read_text().replace(ns,updated))
    ninja=(source/'build.ninja').read_text().replace(str(source),str(dest.resolve())).replace(ns,updated)
    (dest/'build.ninja').write_text(ninja)
    (dest/'original-sha256').write_text(hashlib.sha256((source/(ns+'.so')).read_bytes()).hexdigest()+'\n')
    f=d/'mainloop_fwd_sm90_tma_gmma_ws.hpp';s=f.read_text()
    helper=f'''
__device__ __forceinline__ unsigned long long rec_clock() {{
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;
}}
__device__ __forceinline__ void rec_meta(unsigned long long* b,unsigned slot,unsigned long long t) {{
  if(b) b[{HEAD}+blockIdx.x*{META}+slot]=t;
}}
__device__ __forceinline__ void rec_mark(unsigned long long* b,unsigned wg,unsigned tile,unsigned op,unsigned side) {{
  if (b && tile<{TILES} && blockIdx.x==b[1] && b[0]==1 && (threadIdx.x%128)==0)
    b[{HEAD+CTAS*META}+(((wg*{TILES}+tile)*{len(OPS)}+op)*2+side)] = rec_clock();
}}
'''
    s=one(s,'// POC timeline: globaltimer',helper+'\n// POC timeline: globaltimer')
    ptr='mainloop_params.kv_trace'
    def mark(op,side):
        return f'rec_mark({ptr},threadIdx.x/128,n_block,{OPS.index(op)},{side});'
    if kind=='detail':
        def prod(v):
            for plane in 'KV':
                low=plane.lower()
                phrase=f'pipeline_{low}.producer_acquire(smem_pipe_write_{low});'
                v=one(v,phrase,mark('producer_'+plane+'_acquire',0)+'\n'+phrase+'\n'+mark('producer_'+plane+'_acquire',1))
                a=f'copy(mainloop_params.tma_load_{plane}.with(';i=v.index(a);j=v.index(');',i)+2
                v=v[:i]+mark('producer_'+plane+'_TMA_issue',0)+'\n'+v[i:j]+'\n'+mark('producer_'+plane+'_TMA_issue',1)+v[j:]
            return v
        s=part(s,'auto load_step = [&](int n_valid_block, int masking_step)', '        n_block = n_block_max - 1;',prod)
    anchor='''    } else {
      auto fwd_step = [&](int n_block_valid, int masking_step) {
        int n_block = !Is_arbitrary ? n_block_valid : sValidBlockIds[n_block_valid];'''
    setup='''
      auto* recbuf=mainloop_params.kv_trace;
      unsigned mode=0;
      if(recbuf && (threadIdx.x%128)==0 && blockIdx.x==recbuf[1]) mode=recbuf[0];
      unsigned long long history_sum=0,target_sum=0,ts=0;'''
    end_loop='''      // Tell warp 0 that smem_q is ready
      cutlass::arch::NamedBarrier::arrive(
          NumMmaThreads + cutlass::NumThreadsPerWarp,
          static_cast<int>(FwdNamedBarriers::QueryEmpty));
    }
    for (int i = 0; i < size(tOrO); ++i) {'''
    if kind=='sparse':
        s=one(s,anchor,anchor.replace('      auto fwd_step',setup+'\n      auto fwd_step')+'''
        auto rb = [&](unsigned m){ if(mode==m)ts=rec_clock(); };
        auto re = [&](unsigned m){ if(mode==m){ auto dt=rec_clock()-ts;
          if(n_block*kBlockN<actual_seqlen_h)history_sum+=dt; else target_sum+=dt;
        }};
        rb(5); re(5);''')
        s=one(s,end_loop,'''      if(mode){
        unsigned lane=threadIdx.x/128-1;
        recbuf[4+lane*2]=history_sum; recbuf[5+lane*2]=target_sum;
      }
'''+end_loop)
    op_modes={'consumer_K_wait':1,'consumer_V_wait':1,'mask_SiLU_cast':2,
        'QK_issue':3,'QK_retire':3,'PV_issue':3,'PV_retire':3,'WG_schedule':4}
    def timer(name,end):
        return mark(name,end) if kind=='detail' else f'{"re" if end else "rb"}({op_modes[name]});'
    def cons(v):
        for name,literal in [('consumer_K_wait','consumer_wait(pipeline_k, smem_pipe_read_k);'),('consumer_V_wait','consumer_wait(pipeline_v, smem_pipe_read_v);'),('WG_schedule','warp_scheduler_barrier_sync();')]:
            v=one(v,literal,timer(name,0)+'\n'+literal+'\n'+timer(name,1))
        for flag,gemm in [('!Has_rab','QK'),('false','PV')]:
            a='flash::gemm</*zero_init=*/'+flag+', /*wg_wait=*/-1>';i=v.index(a);j=v.index(');',i)+2
            v=v[:i]+timer(gemm+'_issue',0)+'\n'+v[i:j]+'\n'+timer(gemm+'_issue',1)+v[j:]
            i=v.index('warpgroup_wait<0>();',i);j=i+len('warpgroup_wait<0>();')
            v=v[:i]+timer(gemm+'_retire',0)+'\n'+v[i:j]+'\n'+timer(gemm+'_retire',1)+v[j:]
        v=one(v,'for (int i = 0; i < size(tSrS); ++i) {',timer('mask_SiLU_cast',0)+'\nfor (int i = 0; i < size(tSrS); ++i) {')
        a=timer('consumer_V_wait',0)+'\nconsumer_wait(pipeline_v, smem_pipe_read_v);'
        return one(v,a,timer('mask_SiLU_cast',1)+'\n'+a)
    start='''    } else {
      auto fwd_step''' if kind=='detail' else setup
    s=part(s,start,'      };\n      n_block = n_block_max - 1;',cons)
    f.write_text(s)
    f=d/'hstu_fwd_kernel.h';s=f.read_text()
    s=one(s,'  if (mainloop_params.kv_trace != nullptr && threadIdx.x == 0) atomicMin(mainloop_params.kv_trace, hpoc_gtimer());','''  if (!threadIdx.x && mainloop_params.kv_trace) {
    unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id));rec_meta(mainloop_params.kv_trace,0,id+1);rec_meta(mainloop_params.kv_trace,1,rec_clock());
  }''')
    def kern(v):
        a='        collective_mainloop.load('
        v=one(v,a,'''        if(!threadIdx.x && mainloop_params.kv_trace) {
          rec_meta(mainloop_params.kv_trace,2,m_block+1); rec_meta(mainloop_params.kv_trace,3,bidh+1);
        }
'''+a)
        v=one(v,'      collective_mainloop.load_tail(','''      if(!threadIdx.x)rec_meta(mainloop_params.kv_trace,4,rec_clock());
      collective_mainloop.load_tail(''')
        v=one(v,'      collective_epilogue.store(\n          epilogue_params,','''      if(threadIdx.x%128==0)rec_meta(mainloop_params.kv_trace,4+threadIdx.x/128,rec_clock());
      collective_epilogue.store(
          epilogue_params,''')
        v=one(v,'''    if (mainloop_params.kv_trace != nullptr && threadIdx.x % cutlass::NumThreadsPerWarpGroup == 0)
      atomicMax(mainloop_params.kv_trace + 1, hpoc_gtimer());''','''    if(threadIdx.x%128==0)rec_meta(mainloop_params.kv_trace,7+threadIdx.x/128,rec_clock());''')
        v=one(v,'  }\n}\n\ntemplate <typename Ktraits, typename TileScheduler, typename Seqlen_traits>','''  }
  if(!threadIdx.x)rec_meta(mainloop_params.kv_trace,7,rec_clock());
}

template <typename Ktraits, typename TileScheduler, typename Seqlen_traits>''')
        return v
    s=part(s,'  // Producer','    compute_attn_ws_fp8(',kern)
    f.write_text(s)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('dst',type=Path);o=a.parse_args()
    for cap in (24,80,64):
        for kind in MODES:generate(o.dst,cap,kind)
