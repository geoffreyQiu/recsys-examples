"""Nonclustered, no-global-scratch FP8 producers with independent K/V decode teams."""
import fcntl
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent

def once(s,old,new):
    if s.count(old)!=1:
        raise ValueError(f'Unexpected released source around {old[:90]}')
    return s.replace(old,new)

def source(kw,base):
    out={p.name:p.read_text() for p in base.iterdir() if p.suffix in ('.py','.cuh','.inc')}
    for f in ('matched.py','prepare.py'):
        out[f]=once(out[f],'hpoc_wire{threads}_gap_bulkdual','hpoc_wire{threads}_localw'+str(kw))
    anchor='template<bool IsK, int Dim, int Rows, class Smem, class Params>'
    out['fp8_sm90.cuh']=once(out['fp8_sm90.cuh'],anchor,(HERE/'planes.cuh').read_text()+'\n'+anchor)
    anchor='      if (leader) {\n        if (has_history) tile_wait(nb);'
    out['load_tiles.inc']=once(out['load_tiles.inc'],anchor,(HERE/'path.inc').read_text().replace('K_WARPS_VALUE',str(kw))+anchor)
    # The K pipeline's expectation is credited by warp zero; the V history
    # pipeline's expectation by the first V warp. Generic candidate logic still
    # acquires V with warp-zero's leader. Exactly one issues either expectation.
    patch='''    kernel='hstu_fwd_kernel.h'
    edit(kernel,'  MainloopPipeline pipeline_v(\\n      shared_storage.pipeline_v, pipeline_params, ClusterShape{});',
         '  auto v_params=pipeline_params;\\n  v_params.is_leader = warp_group_thread_idx==0 || warp_group_thread_idx==K_LEADER;\\n  MainloopPipeline pipeline_v(\\n      shared_storage.pipeline_v, v_params, ClusterShape{});')
'''
    out['prepare.py']=once(out['prepare.py'],'    return dest',patch.replace('K_LEADER',str(32*kw))+'    return dest')
    if kw==4:
        # Append WG3 after native math WGs 1/2 so every original consumer
        # thread keeps its hardware ID and its CuTe fragment assignment.
        out['prepare.py']=once(out['prepare.py'],'    return dest',(HERE/'wide_prepare.inc').read_text()+'    return dest')
        out['fp8_sm90.cuh']=once(out['fp8_sm90.cuh'],'IsK ? WarpsK : (4-WarpsK)','4')
        out['fp8_sm90.cuh']=once(out['fp8_sm90.cuh'],'threadIdx.x/32-(IsK ? 0 : WarpsK)',
                                 '(threadIdx.x % 128)/32')
        out['load_tiles.inc']=out['load_tiles.inc'].replace('hpoc_wire::producer_sync();',
                                 'cutlass::arch::NamedBarrier::sync(256,7);')
        # The legacy generic stage uses a 128-lane scratch layout. All
        # candidate/history panels are full for this aligned C1024 route.
        out['matched.py']=once(out['matched.py'],"'HDIM32','HDIM64','86OR89'","'HDIM32','HDIM64','HDIM256','86OR89'")
        out['matched.py']=once(out['matched.py'],"glob('*_causal_target_sm90.cu')","glob('*hdim128*_causal_target_sm90.cu')")
        check="""    if (dim!=128 or threads!=128 or group!=1 or max_q!=1024 or max_k!=history+1024 or
            history<=0 or history%(128 if dim==128 else 64) or q.shape[0]!=(cu_q.numel()-1)*1024 or
            k.shape[0]!=(cu_q.numel()-1)*max_k or num_targets is None):
        raise ValueError('The 256-thread producer requires head dimension 128, aligned uniform history and 1,024 candidates')
"""
        out['matched.py']=once(out['matched.py'],'    blocks = (history+63)//64',check+'    blocks = (history+63)//64')
    return out

def frozen():
    return HERE.parent/'templates'/'bulkdual'

def generated(name,files):
    root=Path(os.environ.get('FP8_CLUSTER_ROOT',HERE.parent))/'build'/name
    root.mkdir(parents=True,exist_ok=True)
    with (root/'generation.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        for filename,data in files.items():
            p=root/filename
            if not p.exists() or p.read_text()!=data:
                p.write_text(data)
    key='hpoc_exact_'+name
    spec=importlib.util.spec_from_file_location(key,root/'__init__.py',submodule_search_locations=[str(root)])
    mod=importlib.util.module_from_spec(spec)
    sys.modules[key]=mod
    spec.loader.exec_module(mod)
    mod.binary_path=lambda threads=128: root/'objects'/str(threads)/f'hpoc_wire{threads}_{name}.so'
    return mod

def validate_register_pool(mod,producer,consumer,wide=False):
    build=mod.build
    @lru_cache(maxsize=None)
    def checked(threads=128,verbose=False):
        ops=build(threads,verbose)
        for dim in ((128,) if wide else (128,256)):
            obj=mod.binary_path(threads).parent/f'hstu_fwd_hdim{dim}_bf16_causal_target_sm90.cuda.o'
            resource=subprocess.check_output(['cuobjdump','--dump-resource-usage',str(obj)],text=True)
            count=int(re.search(r'REG:(\d+)',resource).group(1))
            warp_pool=((count*32+255)//256)*256
            total=128*((2 if wide else 1)*producer+2*consumer)
            if total>min((16 if wide else 12)*warp_pool,65536):
                raise RuntimeError(f'Unsafe WG register split on D{dim}: {count}/thread compiled, {total} needed')
        return ops
    mod.build=checked
    return mod

@lru_cache(maxsize=3)
def load(k_warps):
    if k_warps not in (2,3,4):
        raise ValueError('Expected 2, 3 or 4 K warps')
    mod=generated(f'localw{k_warps}',source(k_warps,frozen()))
    return validate_register_pool(mod,24,232,wide=True) if k_warps==4 else mod

@lru_cache(maxsize=None)
def load_wide_budget(producer_regs):
    if producer_regs not in (32,48,64,80,96):
        raise ValueError('Unexpected register budget for wide FP8 producer')
    consumer_regs=256-producer_regs
    name=f'localsw{producer_regs}'
    files=source(4,frozen())
    for path in ('matched.py','prepare.py'):
        files[path]=once(files[path],'hpoc_wire{threads}_localw4','hpoc_wire{threads}_'+name)
    edits=f"""    edit(kernel, 'warpgroup_reg_dealloc<Ktraits::kNWarps == 12 ? 24 : 32>()','warpgroup_reg_dealloc<{producer_regs}>()')
    edit(kernel, 'warpgroup_reg_alloc<232>()','warpgroup_reg_alloc<{consumer_regs}>()')
"""
    files['prepare.py']=once(files['prepare.py'],'    return dest',edits+'    return dest')
    return validate_register_pool(generated(name,files),producer_regs,consumer_regs,wide=True)

@lru_cache(maxsize=None)
def load_budget(producer_regs):
    if producer_regs not in (48,64,72,80,96,112):
        raise ValueError('Unexpected FP8 producer register budget')
    # ptxas allocates 168 registers per lane for the 12-warp CUDA launch:
    # 64,512 registers are initially assigned to this CTA (504 per WG lane).
    # Dynamic increments must stay inside the allocated CTA pool.
    consumer_regs=((504-producer_regs)//16)*8
    name=f'localr{producer_regs}'
    files={p.name:p.read_text() for p in frozen().iterdir() if p.suffix in ('.py','.cuh','.inc')}
    for path in ('matched.py','prepare.py'):
        files[path]=once(files[path],'hpoc_wire{threads}_gap_bulkdual','hpoc_wire{threads}_'+name)
    # The physical CTA has one unchanged producer warpgroup and two math
    # warpgroups. 128*(producer + 2*consumer) fits the 65,536-register SM.
    edits=f"""    edit(kernel, 'warpgroup_reg_dealloc<Ktraits::kNWarps == 12 ? 24 : 32>()','warpgroup_reg_dealloc<{producer_regs}>()')
    edit(kernel, 'warpgroup_reg_alloc<Ktraits::kNWarps == 12 ? 240 : 160>()','warpgroup_reg_alloc<{consumer_regs}>()')
"""
    files['prepare.py']=once(files['prepare.py'],'    return dest',edits+'    return dest')
    return validate_register_pool(generated(name,files),producer_regs,consumer_regs)

@lru_cache(maxsize=None)
def load_native_bf16(producer_regs,control='native'):
    """Compile the original BF16 GPU attention for a register-only negative control."""
    if producer_regs not in (24,32,48,64,72,80,96,112):
        raise ValueError('Unexpected BF16 producer register budget')
    consumer_regs=240 if producer_regs==24 else ((504-producer_regs)//16)*8
    if control not in ('native','thin232','wide-idle') or (control!='native' and producer_regs!=24):
        raise ValueError('Expected original BF16 or 24-register architecture control')
    if control!='native':
        consumer_regs=232
    name=f'bfreg{producer_regs}' if control=='native' else 'bf'+control.replace('-','')
    files={p.name:p.read_text() for p in frozen().iterdir() if p.suffix in ('.py','.cuh','.inc')}
    for path in ('matched.py','prepare.py'):
        files[path]=once(files[path],'hpoc_wire{threads}_gap_bulkdual','hpoc_wire{threads}_'+name)
    # The source before the launch patch copies native stock HSTU and narrows
    # the Python binding to this experiment's target/causal BF16 op. Preserve
    # the pristine BF16 mainloop, scheduler, shared storage and 32-thread TMA
    # producer. The host wrapper sets the unused KV-wait and wire fields to zero.
    initial=files['prepare.py'].index("    launch = 'hstu_fwd_launch_template.h'")
    edits=f"""    kernel='hstu_fwd_kernel.h'
    edit(kernel, 'warpgroup_reg_dealloc<Ktraits::kNWarps == 12 ? 24 : 32>()','warpgroup_reg_dealloc<{producer_regs}>()')
    edit(kernel, 'warpgroup_reg_alloc<Ktraits::kNWarps == 12 ? 240 : 160>()','warpgroup_reg_alloc<{consumer_regs}>()')
    return dest
"""
    if control=='wide-idle':
        files['matched.py']=once(files['matched.py'],"'HDIM32','HDIM64','86OR89'","'HDIM32','HDIM64','HDIM256','86OR89'")
        files['matched.py']=once(files['matched.py'],"glob('*_causal_target_sm90.cu')","glob('*hdim128*_causal_target_sm90.cu')")
        widen="""    edit('hstu_fwd_launch_template.h', 'Kernel_traits::kNWarps * cutlass::NumThreadsPerWarp;',
         '(Kernel_traits::kNWarps + 4) * cutlass::NumThreadsPerWarp;')
    edit(kernel, 'Ktraits::kNWarps* cutlass::NumThreadsPerWarp,',
         '(Ktraits::kNWarps + 4)* cutlass::NumThreadsPerWarp,')
    edit(kernel, '  if (warp_group_idx == 0) {',
         '  static_assert(Ktraits::kNWarps==12);\\n  if (warp_group_idx==3) {\\n    cutlass::arch::warpgroup_reg_dealloc<24>();\\n    return;\\n  }\\n  if (warp_group_idx == 0) {')
"""
        edits=once(edits,'    return dest',widen+'    return dest')
    files['prepare.py']=files['prepare.py'][:initial]+edits
    return validate_register_pool(generated(name,files),producer_regs,consumer_regs,wide=(control=='wide-idle'))
