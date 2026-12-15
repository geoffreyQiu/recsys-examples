    static_assert(!IntraWGOverlap && !Has_rab && !Is_arbitrary && Is_target);
    static_assert(size(ClusterShape{}) == 1);
    const bool leader = threadIdx.x == 0;
    // The same warp as the baseline handles the Q barrier and TMA.
    if (threadIdx.x < 32) {
      cutlass::arch::NamedBarrier::sync(NumMmaThreads + cutlass::NumThreadsPerWarp,
          static_cast<int>(FwdNamedBarriers::QueryEmpty));
      if (leader) {
        shared_storage.barrier_Q.arrive_and_expect_tx(TmaTransactionBytesQ);
        copy(mainloop_params.tma_load_Q.with(
            reinterpret_cast<cutlass::arch::ClusterTransactionBarrier::ValueType&>(
                shared_storage.barrier_Q), 0), tQgQ, tQsQ);
      }
    }
    shared_storage.barrier_O.wait((work_idx + 1) % 2);
    constexpr int tile_rows = get<1>(TileShape_MNK{});
    for (int it = 0, nb = n_block_max - 1; nb >= n_block_min; ++it, --nb) {
      const bool has_history = nb * tile_rows < kv_hist_len;
      // A partial last candidate tile can physically overlap the next user's
      // history in the jagged carrier. Zero its masked lanes before PV.
      const bool decode = has_history || (nb + 1) * tile_rows > actual_seqlen_k;
      if (leader) {
        if (has_history) tile_wait(nb);
        pipeline_k.producer_acquire(smem_pipe_write_k);
        if (!decode) {
          copy(mainloop_params.tma_load_K.with(
              *pipeline_k.producer_get_barrier(smem_pipe_write_k), mcast_mask_kv),
              tKgK(_, nb), tKsK(_, smem_pipe_write_k.index()));
        }
      }
      if (decode) {
        hpoc_wire::producer_sync();
        hpoc_wire::stage<true, kHeadDim, tile_rows>(mainloop_params, sK,
            smem_pipe_write_k.index(), nb, bidb, bidh_kv, kv_hist_len,
            actual_seqlen_k, seqlen_traits_k.offset, shared_storage.smem_fp8_scratch);
        hpoc_wire::producer_sync();
        if (leader) {
          cutlass::arch::ClusterTransactionBarrier::complete_transaction(
              pipeline_k.producer_get_barrier(smem_pipe_write_k), 0, TmaTransactionBytesK);
        }
      }
      ++smem_pipe_write_k;
      if (leader) {
        pipeline_v.producer_acquire(smem_pipe_write_v);
        if (!decode) {
          copy(mainloop_params.tma_load_V.with(
              *pipeline_v.producer_get_barrier(smem_pipe_write_v), mcast_mask_kv),
              tVgV(_, nb), tVsV(_, smem_pipe_write_v.index()));
        }
      }
      if (decode) {
        hpoc_wire::producer_sync();
        hpoc_wire::stage<false, kHeadDim, tile_rows>(mainloop_params, sVt,
            smem_pipe_write_v.index(), nb, bidb, bidh_kv, kv_hist_len,
            actual_seqlen_k, seqlen_traits_k.offset, shared_storage.smem_fp8_scratch);
        hpoc_wire::producer_sync();
        if (leader) {
          cutlass::arch::ClusterTransactionBarrier::complete_transaction(
              pipeline_v.producer_get_barrier(smem_pipe_write_v), 0, TmaTransactionBytesK);
        }
      }
      ++smem_pipe_write_v;
      if (is_jump && it == n_masking_steps - 1) nb = std::min(nb, n_block_history);
    }
    scheduler.prefetch_next_work(scheduler_params, work_tile_info);
