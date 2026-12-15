"""Fit 32 native query owners in fifteen eight-CTA clusters on a 132-SM H100."""

def once(text,before,after):
    if text.count(before)!=1: raise ValueError(f'One-wave source anchor: {before}')
    return text.replace(before,after)

def fit_producer(source, queued):
    a=source.index('template<class Ktraits,class Params>\n__device__ __noinline__ void push_producer')
    b=source.index('template<bool IsK, int Dim, int Rows, class Smem, class Params>\n__device__ __forceinline__ void stage',a)
    part=source[a:b]
    part=once(part,'owners=w.cluster_size/2;', 'cluster=blockIdx.x/8, owners=cluster?2:4, helpers=8-owners;')
    part=once(part,'group=(blockIdx.x/w.cluster_size)*owners/8;', 'group=(cluster?2+2*cluster:0)/8;')
    for old,new,count in [('panel+=owners','panel+=helpers',3 if queued else 1),
                          ('(panel/owners)%RingSize','(panel/helpers)%RingSize',2 if queued else 1)]:
        if part.count(old)!=count: raise ValueError(f'One-wave source anchor: {old}')
        part=part.replace(old,new)
    if not queued: part=once(part,'panel>=RingSize*owners','panel>=RingSize*helpers')
    return source[:a]+part+source[b:]

def fit(root, queued):
    if not queued:
        path=root/'fp8_sm90.cuh'
        path.write_text(fit_producer(path.read_text(),False))
    path=root/'tile_scheduler.hpp';source=path.read_text()
    source=once(source,'''      int width=params.helper_cluster/2;
      return {int(blockIdx.x)/params.helper_cluster*width + int(blockIdx.x)%width};''',
                '''      int cluster=int(blockIdx.x)/8;
      return {(cluster?2+2*cluster:0)+int(blockIdx.x)%8};''')
    path.write_text(source)
    path=root/'hstu_fwd_launch_template.h';source=path.read_text()
    source=once(source,'grid_dims.x=2u*num_blocks_m*params.h*params.b;', 'grid_dims.x=120u;')
    launch='    CHECK_CUDA(cudaLaunchKernelExC(&cfg, kernel, kargs));'
    source=once(source,launch,'''    if (params.wire.stats) {
      int active=0;
      CHECK_CUDA(cudaOccupancyMaxActiveClusters(&active,kernel,&cfg));
      fprintf(stderr,"FP8 pushfit active_clusters=%d launched=15\\n",active);
    }
'''+launch)
    path.write_text(source)
    path=root/'hstu_fwd_kernel.h';source=path.read_text()
    source=once(source,'rank>=unsigned(cluster_wire.cluster_size/2)', 'rank>=unsigned((blockIdx.x/8)?2:4)')
    enter='    shared_storage.fp8_dsm.consumed=0;'
    source=once(source,enter,enter+'''
    if(!rank && cluster_wire.stats) {
      unsigned long long start;
      asm volatile("mov.u64 %0, %%globaltimer;":"=l"(start));
      cluster_wire.stats[5+2*(blockIdx.x/8)]=start;
    }''')
    leave='  // Finish all peer DSM operations before the earliest CTA can leave.\n  cute::cluster_sync();'
    source=once(source,leave,leave+'''
  if(!threadIdx.x && !rank && cluster_wire.stats) {
    unsigned long long end;
    asm volatile("mov.u64 %0, %%globaltimer;":"=l"(end));
    cluster_wire.stats[6+2*(blockIdx.x/8)]=end;
  }''')
    path.write_text(source)
