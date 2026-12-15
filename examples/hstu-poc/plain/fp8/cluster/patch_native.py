"""Specialize only the FP8 data producer and keep the native MMA/epilogue CTA-local."""
import os
import shutil
from pathlib import Path

def patch_native(root, dest):
    def change(name, old, new, expected=1):
        path=root/name
        source=path.read_text()
        if source.count(old)!=expected:
            raise ValueError(f'{name}: expected {expected} copies of {old!r}, saw {source.count(old)}')
        path.write_text(source.replace(old,new))
    # CuTe's native pipeline here deliberately has logical size 1: candidate
    # lengths/slot phases differ by query owner. Map singleton releases to self
    # rather than physical cluster rank zero, and retain singleton operand slicing.
    cutlass=Path(os.environ['HPOC_CUTLASS'])
    rel=Path('cutlass/pipeline/sm90_pipeline.hpp')
    pipeline=(cutlass/'include'/rel).read_text()
    old='is_signaling_thread_ = true;\n        dst_blockid_ = 0;'
    if pipeline.count(old)!=1: raise ValueError('Unexpected CUTLASS singleton pipeline release')
    local=dest/'override'/rel
    # sm100_pipeline.hpp includes its sibling by basename; keep the pipeline
    # directory together to avoid pulling a second copy of the singleton class.
    shutil.copytree((cutlass/'include'/rel).parent,local.parent,dirs_exist_ok=True)
    local.write_text(pipeline.replace(old,'is_signaling_thread_ = true;\n        dst_blockid_ = cute::block_rank_in_cluster();'))
    main='mainloop_fwd_sm90_tma_gmma_ws.hpp'
    change(main,'uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();','uint32_t block_rank_in_cluster = 0;',2)
    change(main,'shared_storage.barrier_O.arrive(cta_id, lane_predicate);',
                'shared_storage.barrier_O.arrive(cute::block_rank_in_cluster(), lane_predicate);',2)
    # For a static cluster-coherent persistent assignment, sibling CTAs always
    # advance to the same user and head even when one CTA finishes earlier.
    change('tile_scheduler.hpp','atomicAdd(params.tile_count_semaphore, 1) + int(gridDim.x);',
            'current_work.tile_idx + int(gridDim.x);')
    sched='tile_scheduler.hpp'
    change(sched,'    int const total_blocks;', '    int helper_cluster;\n    int const total_blocks;')
    change(sched,'        args.num_blocks_m * args.num_head * args.num_batch,',
                 '        0, args.num_blocks_m * args.num_head * args.num_batch,')
    change(sched,'  WorkTileInfo get_initial_work() const {\n    return {int(blockIdx.x)};',
                 """  WorkTileInfo get_initial_work(Params const& params) const {
    if(params.helper_cluster) {
      int width=params.helper_cluster/2;
      return {int(blockIdx.x)/params.helper_cluster*width + int(blockIdx.x)%width};
    }
    return {int(blockIdx.x)};""")
    launch='hstu_fwd_launch_template.h'
    change(launch,'dim3 grid_dims = Scheduler::get_grid_dim(scheduler_args, params.num_sm);',
           '''dim3 grid_dims = Scheduler::get_grid_dim(scheduler_args, params.num_sm);
  const int physical_cluster=params.wire.cluster_size;
  if (physical_cluster!=2 && physical_cluster!=4 && physical_cluster!=8) { CHECK_CUDA(cudaErrorInvalidConfiguration); }
  grid_dims.x=std::min(int(grid_dims.x)/physical_cluster*physical_cluster,
                       num_blocks_m*int(params.h)*int(params.b));''')
    change(launch,'Scheduler::to_underlying_arguments(scheduler_args);',
                  'Scheduler::to_underlying_arguments(scheduler_args);\n  scheduler_params.helper_cluster=(params.wire.cluster_method==4 || params.wire.cluster_method==5)?params.wire.cluster_size:0;')
    change(launch, '  if (smem_size >= 48 * 1024)', '''  if ((params.wire.cluster_method==4 || params.wire.cluster_method==5)) {
    smem_size=std::max(smem_size,int(hpoc_wire::RingHeader+hpoc_wire::RingSize*hpoc_wire::RingBytes));
  }
  if (smem_size >= 48 * 1024)''')
    change(launch,'  static constexpr int ctaSize =',"""  if ((params.wire.cluster_method==4 || params.wire.cluster_method==5)) {
    grid_dims.x=2u*num_blocks_m*params.h*params.b;
  }
  static constexpr int ctaSize =""")
    change(launch,'attrs[0].val.clusterDim.x = cluster_dims.x;', 'attrs[0].val.clusterDim.x = physical_cluster;')
    change('kernel_traits.h','  alignas(128) uint8_t smem_fp8_scratch[', '  hpoc_wire::ClusterExchange fp8_dsm;\n  alignas(128) uint8_t smem_fp8_scratch[')
    kernel='hstu_fwd_kernel.h'
    # This header defines an independent FP8-consumer kernel as well. Only its
    # BF16 native implementation runs for these packed-history benchmarks.
    path=root/kernel
    code=path.read_text()
    a,b=code.index('    compute_attn_ws('),code.index('    compute_attn_ws_fp8(')
    part=code[a:b]
    anchor='  // Obtain warp index'
    if part.count(anchor)!=1: raise ValueError('Missing BF16 kernel init')
    part=part.replace(anchor,'''  if (threadIdx.x < 2) {
    shared_storage.fp8_dsm.ready[threadIdx.x]=0;
    shared_storage.fp8_dsm.dma_ack[threadIdx.x]=0;
  }
  if(threadIdx.x<8) shared_storage.fp8_dsm.requests[threadIdx.x].tag=0;
  const auto& cluster_wire=mainloop_params.wire;
  unsigned rank=cute::block_rank_in_cluster();
  const bool helper=(cluster_wire.cluster_method==4 || cluster_wire.cluster_method==5) && rank>=unsigned(cluster_wire.cluster_size/2);
  if(threadIdx.x==0) {
    shared_storage.fp8_dsm.consumed=0;
    if(cluster_wire.stats) atomicAdd(cluster_wire.stats+(helper?1:0),1ull);
  }
  if(helper && threadIdx.x<hpoc_wire::RingSize) {
    reinterpret_cast<hpoc_wire::HelperHeader*>(shared_memory)->published[threadIdx.x]=0;
  }
  // Every peer and its shared storage must exist before any DSM handshake.
  cute::cluster_sync();
  if(helper) {
    if(cluster_wire.cluster_method==5) hpoc_wire::push_producer<Ktraits>(mainloop_params,
        reinterpret_cast<unsigned char*>(shared_memory),shared_storage.fp8_dsm);
    else hpoc_wire::ring_producer<Ktraits::kBlockN,Ktraits::kHeadDim>(mainloop_params,
        reinterpret_cast<unsigned char*>(shared_memory),cute::cast_smem_ptr_to_uint(&shared_storage.fp8_dsm.consumed));
    cute::cluster_sync();
    return;
  }
''' +anchor)
    part=part.replace('scheduler.get_initial_work()', 'scheduler.get_initial_work(scheduler_params)')
    end=part.rfind('\n}')
    if end<0: raise ValueError('Missing BF16 kernel epilogue')
    part=part[:end]+'\n  // Finish all peer DSM operations before the earliest CTA can leave.\n  cute::cluster_sync();'+part[end:]
    path.write_text(code[:a]+part+code[b:])
