"""Compile one Hopper decode configuration into its own native kernel image."""
import re
from pathlib import Path

_FIELDS=re.compile(r'\b(?:[A-Za-z_]\w*\.wire|cw|w|cluster_wire)\.(cluster_method|cluster_size|shared_eighths)\b')

def specialize(root, size, share, method, queued=False, regs32=False, three_helpers=False, mixed=False, fitted=False):
    if fitted:
        from .onewave import fit
        fit(root, queued)
    if mixed:
        from .blend import blend
        blend(root, share)
    values={'cluster_method':method,'cluster_size':size,'shared_eighths':share}
    files=('fp8_sm90.cuh','mainloop_fwd_sm90_tma_gmma_ws.hpp','hstu_fwd_kernel.h','hstu_fwd_launch_template.h')
    for filename in files:
        path=root/filename
        source=path.read_text()
        if queued and filename=='fp8_sm90.cuh':
            start=source.index('template<class Ktraits,class Params>\n__device__ __noinline__ void push_producer')
            finish=source.index('template<bool IsK, int Dim, int Rows, class Smem, class Params>\n__device__ __forceinline__ void stage', start)
            source=source[:start]+Path(__file__).with_name('pushq.inc').read_text()+'\n'+source[finish:]
            if fitted:
                from .onewave import fit_producer
                source=fit_producer(source,True)
        if three_helpers and filename=='fp8_sm90.cuh':
            start=source.index('template<class Ktraits,class Params>\n__device__ __noinline__ void push_producer')
            finish=source.index('template<bool IsK, int Dim, int Rows, class Smem, class Params>\n__device__ __forceinline__ void stage', start)
            push=source[start:finish]
            for before,after in (
                    ('owners=w.cluster_size/2;', 'owners=w.cluster_size/4, helpers=3*owners;'),
                    ('panel+=owners','panel+=helpers'),('(panel/owners)%RingSize','(panel/helpers)%RingSize'),
                    ('panel>=RingSize*owners','panel>=RingSize*helpers')):
                if push.count(before)!=1: raise ValueError(f'Unexpected 1:3 helper mapping at {before}')
                push=push.replace(before,after)
            source=source[:start]+push+source[finish:]
        if three_helpers and filename=='hstu_fwd_launch_template.h':
            old='grid_dims.x=2u*num_blocks_m*params.h*params.b;'
            if source.count(old)!=1: raise ValueError('Expected one-auxiliary CTA grid')
            source=source.replace(old,'grid_dims.x=4u*num_blocks_m*params.h*params.b;')
        if three_helpers and filename=='hstu_fwd_kernel.h':
            old='rank>=unsigned(cluster_wire.cluster_size/2)'
            if source.count(old)!=1: raise ValueError('Expected one-auxiliary CTA role')
            source=source.replace(old,'rank>=unsigned(cluster_wire.cluster_size/4)')
        source,count=_FIELDS.subn(lambda m:str(values[m.group(1)]),source)
        if not count:
            raise ValueError(f'Expected runtime controls in {filename}')
        if regs32 and filename=='hstu_fwd_kernel.h':
            cap='warpgroup_reg_dealloc<Ktraits::kNWarps == 12 ? 24 : 32>()'
            if source.count(cap)!=1: raise ValueError('Expected one BF16 warpgroup register allocation')
            source=source.replace(cap,'warpgroup_reg_dealloc<32>()')
            math='warpgroup_reg_alloc<Ktraits::kNWarps == 12 ? 240 : 160>()'
            if source.count(math)!=1: raise ValueError('Expected two matched BF16 math warpgroups')
            source=source.replace(math,'warpgroup_reg_alloc<232>()')
        if filename=='fp8_sm90.cuh':
            for name in ('store_stripe','dsm_stage'):
                source=source.replace(f'__noinline__ void {name}(',f'__forceinline__ void {name}(')
            source=source.replace('for(unsigned peer=0;peer<peers;++peer)', '\n    #pragma unroll\n    for(unsigned peer=0;peer<peers;++peer)')
            source=source.replace('for (unsigned peer=0; peer<peers; ++peer)', '\n    #pragma unroll\n    for (unsigned peer=0; peer<peers; ++peer)')
        path.write_text(source)
    if three_helpers:
        path=root/'tile_scheduler.hpp'
        source=path.read_text()
        old='int width=params.helper_cluster/2;'
        if source.count(old)!=1: raise ValueError('Expected the auxiliary tile scheduler')
        path.write_text(source.replace(old,'int width=params.helper_cluster/4;'))
