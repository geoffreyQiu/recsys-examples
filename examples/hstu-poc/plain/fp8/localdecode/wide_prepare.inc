    edit(launch, 'cutlass::NumThreadsPerWarpGroup, HPOC_DECODE_THREADS>',
         'cutlass::NumThreadsPerWarpGroup, 256>')
    edit(launch, 'Kernel_traits::kNWarps * cutlass::NumThreadsPerWarp;',
         '(Kernel_traits::kNWarps + 4) * cutlass::NumThreadsPerWarp;')
    edit(kernel, 'Ktraits::kNWarps* cutlass::NumThreadsPerWarp,',
         '(Ktraits::kNWarps + 4)* cutlass::NumThreadsPerWarp,')
    edit(kernel, 'pipeline_params.role = warp_group_idx == 0',
         'pipeline_params.role = (warp_group_idx == 0 || warp_group_idx == 3)')
    edit(kernel, 'v_params.is_leader = warp_group_thread_idx==0 || warp_group_thread_idx==128;',
         'v_params.is_leader = threadIdx.x==0 || threadIdx.x==384;')
    edit(kernel, 'if (warp_group_idx == 0) {\n    // Producer',
         'static_assert(Ktraits::kNWarps==12);\n  if (warp_group_idx==0 || warp_group_idx==3) {\n    // Producer')
    edit(kernel, 'if (threadIdx.x < HPOC_DECODE_THREADS) {', '{')
    edit(kernel, 'warpgroup_reg_alloc<Ktraits::kNWarps == 12 ? 240 : 160>()',
         'warpgroup_reg_alloc<232>()')
    # Both producer groups execute their copy of the same scheduler loop, with
    # its single semaphore/next-tile writer still exclusively on physical lane 0.
    edit(sched, 'if (threadIdx.x % NumProducerThreads == 0)', 'if (threadIdx.x == 0)',2)
    edit(kernel, '      collective_mainloop.load_tail(', '      if (threadIdx.x<128) collective_mainloop.load_tail(')
