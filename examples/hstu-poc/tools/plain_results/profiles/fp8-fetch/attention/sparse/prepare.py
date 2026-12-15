"""Time one operation class on two WGs of one designated output owner; write totals only after tile loop."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from patch import ORIGINAL,sub,fragment

def patch(root):
    d=root/'attn/hstu_hopper';f=d/'mainloop_fwd_sm90_tma_gmma_ws.hpp';s=f.read_text()
    a='''    } else {
      auto fwd_step = [&](int n_block_valid, int masking_step) {
        int n_block = !Is_arbitrary ? n_block_valid : sValidBlockIds[n_block_valid];'''
    s=sub(s,a,'''    } else {
      auto* profile=mainloop_params.wire.stats;
      unsigned probe=0;
      if (profile && (threadIdx.x==128 || threadIdx.x==256) && blockIdx.x==profile[41])
        probe=profile[40];
      unsigned long long elapsed_history=0,elapsed_candidates=0,started=0;
      auto tick=[](){
        unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;
      };
      auto fwd_step = [&](int n_block_valid, int masking_step) {
        int n_block = !Is_arbitrary ? n_block_valid : sValidBlockIds[n_block_valid];
        auto begin_range=[&](unsigned code){ if(probe==code)started=tick(); };
        auto end_range=[&](unsigned code){ if(probe==code){
          const unsigned long long dt=tick()-started;
          if(n_block*kBlockN<actual_seqlen_h) elapsed_history+=dt; else elapsed_candidates+=dt;
        }};
        begin_range(4);end_range(4);''')
    def change(part):
        def wrap(part,phrase,code):
            return sub(part,phrase,f'begin_range({code});\n        '+phrase+f'\n        end_range({code});')
        for pl in ('k','v'):
            part=wrap(part,f'consumer_wait(pipeline_{pl}, smem_pipe_read_{pl});',1)
        first='for (int i = 0; i < size(tSrS); ++i) {'
        part=sub(part,first,'begin_range(2);\n        '+first)
        first='begin_range(1);\n        consumer_wait(pipeline_v, smem_pipe_read_v);'
        part=sub(part,first,'end_range(2);\n        '+first)
        for flag in ('!Has_rab','false'):
            i=part.index('flash::gemm</*zero_init=*/'+flag+', /*wg_wait=*/-1>');j=part.index(');',i)+2
            part=part[:i]+'begin_range(3);\n        '+part[i:j]+'\n        end_range(3);'+part[j:]
        part=sub(part,'warpgroup_wait<0>();', 'begin_range(3);\n        warpgroup_wait<0>();\n        end_range(3);',2)
        return part
    s=fragment(s,'        begin_range(4);end_range(4);','      };\n      n_block = n_block_max - 1;',change)
    a='''      // Tell warp 0 that smem_q is ready
      cutlass::arch::NamedBarrier::arrive(
          NumMmaThreads + cutlass::NumThreadsPerWarp,
          static_cast<int>(FwdNamedBarriers::QueryEmpty));
    }
    for (int i = 0; i < size(tOrO); ++i) {'''
    s=sub(s,a,'''      if(probe) {
        profile[42+2*(threadIdx.x/128-1)]=elapsed_history;
        profile[43+2*(threadIdx.x/128-1)]=elapsed_candidates;
      }
'''+a)
    f.write_text(s)
    for header in ('fp8_sm90.cuh','mainloop_fwd_sm90_tma_gmma_ws.hpp','hstu_fwd_kernel.h'):
        f=d/header;f.write_text(re.sub(r'atomicAdd\((?:cw|w|cluster_wire)\.stats[^;]*;', '(void)0;',f.read_text()))

def main(dest):
    for name,orig in ORIGINAL.items():
        source=orig/'objects/128';target=dest/name
        shutil.copytree(source/'attn',target/'attn',dirs_exist_ok=True)
        ns='hpoc_wire128_'+name
        ops=target/'attn/hstu_hopper/hstu_ops_gpu.cpp'
        ops.write_text(ops.read_text().replace(ns,ns+'_phase'))
        ninja=(source/'build.ninja').read_text().replace(str(source),str(target.resolve())).replace(ns,ns+'_phase')
        (target/'build.ninja').write_text(ninja.replace('cuda_post_cflags = ','cuda_post_cflags = --ptxas-options=-v '))
        patch(target)
        (target/'original-sha256').write_text(hashlib.sha256((source/(ns+'.so')).read_bytes()).hexdigest()+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('dest',type=Path);main(ap.parse_args().dest)
