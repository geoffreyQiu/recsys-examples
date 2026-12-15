      if constexpr (HPOC_DECODE_THREADS==128 && ((tile_rows==64 && kHeadDim==256) || (tile_rows==128 && kHeadDim==128))) {
        const bool full_tile=(nb+1)*tile_rows <= kv_hist_len;
        if (full_tile && mainloop_params.wire.group_shift==0 && !(mainloop_params.wire.record_bytes & 15)) {
          constexpr int WarpsK=K_WARPS_VALUE;
          if (leader) {
            tile_wait(nb);
            hpoc_wire::issue_twin_planes<kHeadDim,tile_rows>(mainloop_params,nb,bidb,bidh_kv,shared_storage.smem_fp8_scratch);
          }
          hpoc_wire::producer_sync();
          if (threadIdx.x<32*WarpsK) {
            hpoc_wire::finish_twin_plane<true,WarpsK,kHeadDim,tile_rows>(sK,pipeline_k,smem_pipe_write_k,
                shared_storage.smem_fp8_scratch,TmaTransactionBytesK);
          } else {
            hpoc_wire::finish_twin_plane<false,WarpsK,kHeadDim,tile_rows>(sVt,pipeline_v,smem_pipe_write_v,
                shared_storage.smem_fp8_scratch,TmaTransactionBytesK);
          }
          hpoc_wire::producer_sync();
          if (leader) {
            auto* bs=reinterpret_cast<uint64_t*>(shared_storage.smem_fp8_scratch+2*(tile_rows*kHeadDim+128*sizeof(float)));
            cutlass::arch::ClusterTransactionBarrier::invalidate(bs);
            cutlass::arch::ClusterTransactionBarrier::invalidate(bs+1);
          }
          ++smem_pipe_write_k;
          ++smem_pipe_write_v;
          if (is_jump && it==n_masking_steps-1) nb=std::min(nb,n_block_history);
          continue;
        }
      }
