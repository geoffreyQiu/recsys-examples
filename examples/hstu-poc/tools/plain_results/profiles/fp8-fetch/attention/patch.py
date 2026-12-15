"""Add paired globaltimer range markers to private copies of the three selected CUDA variants."""
from pathlib import Path
import argparse
import hashlib
import re
import shutil

P = Path('/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work')
ORIGINAL = dict(
    pc8s8pushqfitinterleaved=P/'fp8-cluster/build-v6/pc8s8pushqfitinterleaved',
    j80pc8s8pushqfitinterleaved=P/'fp8-followup/build/registers/j80pc8s8pushqfitinterleaved',
    bdqfitmr64=P/'fp8-followup/build/boundary/bdqfitmr64')
HEAD=64
CTAS=120
META=8
ROWS=64
OPS=['owner_ready_read','owner_post_K','owner_post_V','candidate_TMA_K_issue','candidate_TMA_V_issue',
     'consumer_wait_K','consumer_QK_issue','consumer_QK_wait0','consumer_scale_mask_silu_cast',
     'consumer_wait_V','consumer_PV_issue','consumer_PV_wait0','helper_gate','helper_load_convert_store',
     'helper_DSM_issue_peer0','helper_DSM_issue_peer1','helper_DSM_issue_peer2','helper_DSM_issue_peer3','private_supply_K','private_supply_V','private_expand_K','private_expand_V',
     'consumer_QK_scheduler','helper_first_ready','helper_first_retired','owner_acquire_K','owner_acquire_V']
WIDTH=HEAD+CTAS*META+8*3*ROWS*len(OPS)*3
def sub(s,a,b,expected=1):
    if s.count(a)!=expected: raise RuntimeError((s.count(a),expected,a[:100]))
    return s.replace(a,b)
def fragment(s,begin,end,change):
    i=s.index(begin);j=s.index(end,i+len(begin));return s[:i]+change(s[i:j])+s[j:]

markers=r"""
namespace hpoc_wire {
__device__ __forceinline__ unsigned long long trace_clock() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;
}
__device__ __forceinline__ void trace_meta(unsigned long long* b,int word,unsigned long long val) {
  if (b) b[@HEAD@ + blockIdx.x * @META@ + word]=val;
}
__device__ __forceinline__ void trace_mark(unsigned long long* b, unsigned tile, int role, int op, int side,
                                          unsigned actor, bool value=false, unsigned long long extra=0) {
  if (b && threadIdx.x==actor && tile<@ROWS@ && blockIdx.x/8==b[40]) {
    auto dst=b+@BASE@+(((((blockIdx.x%8)*3+role)*@ROWS@+tile)*@OPS@+op)*3+side);
    *dst=value?extra:trace_clock();
  }
}
}
"""
# Fixed addresses have exactly one writer per CTA, role, operation, tile and replay.
def mark(ptr,tile,role,op,side,actor,extra=None):
    return (f'hpoc_wire::trace_mark({ptr},{tile},{role},{OPS.index(op)},{side},{actor}'+
            (f',true,{extra}' if extra is not None else '')+');')
def patch(root):
    d=root/'attn/hstu_hopper'
    f=d/'fp8_sm90.cuh';s=f.read_text()
    m=markers
    for a,b in {'HEAD':HEAD,'META':META,'BASE':HEAD+CTAS*META,'ROWS':ROWS,'OPS':len(OPS)}.items():
        m=m.replace('@'+a+'@',str(b))
    s=sub(s,'namespace hpoc_wire {',m+'\nnamespace hpoc_wire {')
    def helper(s):
        gate=lambda op,i:mark('w.stats','nb','panel&1',op,i,'32')
        s=sub(s,'bool valid=false,retired=false;', 'bool valid=false,retired=false; bool logged_ready=false,logged_retired=false;\n'+gate('helper_gate',0))
        # Sampling the first joint gate iteration satisfying each condition attributes
        # long gate times to either delayed ready evidence or native-slot reuse.
        s=sub(s,'}while(!valid || !retired);','''if(w.stats && blockIdx.x/8==w.stats[40]){
          if(valid && !logged_ready){'''+gate('helper_first_ready',0)+''' logged_ready=true;}
          if(retired && !logged_retired){'''+gate('helper_first_retired',0)+''' logged_retired=true;}
        }
      }while(!valid || !retired);\n'''+gate('helper_gate',1))
        s=sub(s,'auto* image=raw+RingHeader+slot*RingBytes;',gate('helper_load_convert_store',0)+'\n    auto* image=raw+RingHeader+slot*RingBytes;')
        s=sub(s,'write_queue_word(&hdr.ready[slot],seq);',gate('helper_load_convert_store',1)+'\n      write_queue_word(&hdr.ready[slot],seq);')
        s=sub(s,'unsigned dst,bar;',f'hpoc_wire::trace_mark(w.stats,nb,panel&1,{OPS.index("helper_DSM_issue_peer0")}+tid,0,tid);'+'\n        unsigned dst,bar;')
        s=sub(s,'panel+=helpers;\n        posted=false;',f'hpoc_wire::trace_mark(w.stats,nb,panel&1,{OPS.index("helper_DSM_issue_peer0")}+tid,1,tid);'+'\n        panel+=helpers;\n        posted=false;')
        return s
    s=fragment(s,'void push_producer(', 'template<bool IsK, int Dim, int Rows, class Smem, class Params>',helper)
    f.write_text(s)
    f=d/'hstu_fwd_kernel.h';s=f.read_text()
    a='  const auto& cluster_wire=mainloop_params.wire;'
    s=sub(s,a,a+'''
  if(!threadIdx.x && cluster_wire.stats) {
    unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    hpoc_wire::trace_meta(cluster_wire.stats,0,sm+1);
    hpoc_wire::trace_meta(cluster_wire.stats,1,hpoc_wire::trace_clock());
  }''')
    s=sub(s,'    cute::cluster_sync();\n    return;', '''    if (!threadIdx.x && cluster_wire.stats) hpoc_wire::trace_meta(cluster_wire.stats,2,hpoc_wire::trace_clock());
    cute::cluster_sync();
    if (!threadIdx.x && cluster_wire.stats) hpoc_wire::trace_meta(cluster_wire.stats,5,hpoc_wire::trace_clock());
    return;''')
    s=sub(s,'  // Finish all peer DSM operations before the earliest CTA can leave.','''  if (cluster_wire.stats && (threadIdx.x%128)==0) hpoc_wire::trace_meta(cluster_wire.stats,2+threadIdx.x/128,hpoc_wire::trace_clock());
  // Finish all peer DSM operations before the earliest CTA can leave.''')
    s=sub(s,'  if(!threadIdx.x && !rank && cluster_wire.stats) {','  if(!threadIdx.x && cluster_wire.stats) hpoc_wire::trace_meta(cluster_wire.stats,5,hpoc_wire::trace_clock());\n  if(!threadIdx.x && !rank && cluster_wire.stats) {')
    f.write_text(s)
    f=d/'mainloop_fwd_sm90_tma_gmma_ws.hpp';s=f.read_text()
    ptr='mainloop_params.wire.stats'
    def producer(s):
        m=lambda op,i:mark(ptr,'nb','0',op,i,'0')
        src=s.index('if (kv_tile_mode == 4)'); j=s.index('if (kv_tile_mode == 3)',src)
        part=s[src:j]
        part=sub(part,'int spins = 0;', 'int spins = 0;\n            '+m('owner_ready_read',0))
        part=sub(part,'kv_got = got;',m('owner_ready_read',1)+'\n            '+mark(ptr,'nb',0,'owner_ready_read',2,'0','spins')+'\n            kv_got = got;')
        s=s[:src]+part+s[j:]
        for plane in ('K','V'):
            low=plane.lower()
            head=f'hpoc_wire::post_push<{"true" if plane=="K" else "false"}>'
            lines=s.splitlines()
            for i,line in enumerate(lines):
                if head in line: lines[i]=m('owner_post_'+plane,0)+'\n'+line+'\n'+m('owner_post_'+plane,1)
            s='\n'.join(lines)+'\n'
            anchor=f'pipeline_{low}.producer_acquire(smem_pipe_write_{low});'
            s=sub(s,anchor,m('owner_acquire_'+plane,0)+'\n'+anchor+'\n'+m('owner_acquire_'+plane,1))
            start=f'copy(mainloop_params.tma_load_{plane}.with('
            i=s.index(start);j=s.index(');',i)+2
            s=s[:i]+m('candidate_TMA_'+plane+'_issue',0)+'\n'+s[i:j]+'\n'+m('candidate_TMA_'+plane+'_issue',1)+s[j:]
            head=f'hpoc_wire::supply<{"true" if plane=="K" else "false"}, false'
            if head in s:
                i=s.index(head);j=s.index(');',i)+2
                s=s[:i]+m('private_supply_'+plane,0)+'\n'+s[i:j]+'\n'+m('private_supply_'+plane,1)+s[j:]
        return s
    s=fragment(s,'    auto tile_wait = [&](int nb)', '    scheduler.prefetch_next_work(scheduler_params, work_tile_info);',producer)
    def consumer(s):
        role='threadIdx.x/128'; actor='(threadIdx.x/128)*128'
        m=lambda op,i:mark(ptr,'n_block',role,op,i,actor)
        for plane,gemm,operand in [('K','QK','!Has_rab'),('V','PV','false')]:
            low=plane.lower()
            anchor=f'consumer_wait(pipeline_{low}, smem_pipe_read_{low});'
            s=sub(s,anchor,m('consumer_wait_'+plane,0)+'\n'+anchor+'\n'+m('consumer_wait_'+plane,1))
            head=f'hpoc_wire::expand<{"true" if plane=="K" else "false"},false'
            if head in s:
                i=s.index(head);j=s.index(');',i)+2
                s=s[:i]+m('private_expand_'+plane,0)+'\n'+s[i:j]+'\n'+m('private_expand_'+plane,1)+s[j:]
            i=s.index('flash::gemm</*zero_init=*/'+operand+', /*wg_wait=*/-1>');j=s.index(');',i)+2
            s=s[:i]+m('consumer_'+gemm+'_issue',0)+'\n'+s[i:j]+'\n'+m('consumer_'+gemm+'_issue',1)+s[j:]
            i=s.index('warpgroup_wait<0>();',i);j=i+len('warpgroup_wait<0>();')
            s=s[:i]+m('consumer_'+gemm+'_wait0',0)+'\n'+s[i:j]+'\n'+m('consumer_'+gemm+'_wait0',1)+s[j:]
        a='warp_scheduler_barrier_sync();'
        s=sub(s,a,m('consumer_QK_scheduler',0)+'\n'+a+'\n'+m('consumer_QK_scheduler',1))
        a='for (int i = 0; i < size(tSrS); ++i) {'
        s=sub(s,a,m('consumer_scale_mask_silu_cast',0)+'\n'+a)
        a=m('consumer_wait_V',0)
        s=sub(s,a,m('consumer_scale_mask_silu_cast',1)+'\n'+a)
        return s
    start='int n_block = !Is_arbitrary ? n_block_valid : sValidBlockIds[n_block_valid];'
    s=fragment(s,start, '      };\n      n_block = n_block_max - 1;',consumer)
    f.write_text(s)
    # The baseline's optional aggregate counters use atomics on every shared panel.
    # With the trace pointer active, drop these unrelated writes from the profiling build.
    for header in ('fp8_sm90.cuh','mainloop_fwd_sm90_tma_gmma_ws.hpp','hstu_fwd_kernel.h'):
        f=d/header
        s=f.read_text()
        s=re.sub(r'atomicAdd\((?:cw|w|cluster_wire)\.stats[^;]*;', '(void)0;',s)
        f.write_text(s)

def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    for name,orig in ORIGINAL.items():
        source=orig/'objects/128'; target=dest/name
        shutil.copytree(source/'attn', target/'attn', dirs_exist_ok=True)
        ns='hpoc_wire128_'+name
        ops=target/'attn/hstu_hopper/hstu_ops_gpu.cpp'
        ops.write_text(ops.read_text().replace(ns,ns+'_phase'))
        ninja=(source/'build.ninja').read_text().replace(str(source),str(target.resolve())).replace(ns,ns+'_phase')
        ninja=ninja.replace('cuda_post_cflags = ','cuda_post_cflags = --ptxas-options=-v ')
        (target/'build.ninja').write_text(ninja)
        patch(target)
        (target/'original-sha256').write_text(hashlib.sha256((source/(ns+'.so')).read_bytes()).hexdigest()+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('dest',type=Path)
    main(ap.parse_args().dest)
