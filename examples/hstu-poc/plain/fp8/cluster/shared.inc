// A cluster is consecutive query owners for one user/head. MMA pipelines and TMA
// descriptor slices remain CTA-local. Only the decoded historical operands travel
// between CTAs. A peer may have a different native slot after its candidate prefix.
__device__ __forceinline__ unsigned dsm_map(unsigned local, unsigned peer) {
  unsigned out;
  asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(out) : "r"(local),"r"(peer));
  return out;
}

// HPOC_DSM_STORE

template<bool IsK, int Dim, int Rows, class Params, class Smem>
__device__ __noinline__ void dsm_stage(Params const& params, Smem smem, int slot, int nb,
    int user, int head, int work_idx, uint64_t* local_barrier, ClusterExchange& exchange) {
  const auto& w = params.wire;
  unsigned rank=cute::block_rank_in_cluster(), peers=w.cluster_size;
  unsigned tid=threadIdx.x;
  const unsigned token=1+work_idx*w.blocks+(w.blocks-1-nb);
  unsigned address=cute::cast_smem_ptr_to_uint(&exchange.ready[IsK ? 0 : 1]);
  // HPOC_DSM_DMA_INIT
  if (tid==0) {
    if (w.stats) atomicAdd(w.stats+2,1ull);
    unsigned descriptor=(token<<4)|unsigned(slot);
    asm volatile("st.release.cluster.shared::cta.u32 [%0],%1;"::"r"(address),"r"(descriptor):"memory");
  }
  if (tid<peers) {
    unsigned mailbox=dsm_map(address,tid), seen;
    do {
      asm volatile("ld.acquire.cluster.shared::cluster.u32 %0,[%1];":"=r"(seen):"r"(mailbox):"memory");
    } while ((seen>>4)!=token);
    exchange.slots[tid]=seen&15u;
  }
  producer_sync();
  // No mailbox can be overwritten until every rank has entered the opposite
  // plane's rendezvous. Both pipeline pointers are valid until each consumer
  // receives its exact 32 KiB of async-completion credits.
  const unsigned barrier_base=cute::cast_smem_ptr_to_uint(local_barrier)-slot*sizeof(uint64_t);
  if(w.cluster_method==6) {
    store_stripe<IsK,Dim,Rows>(params,smem,nb,user,head,exchange,barrier_base);
    return;
  }
  const unsigned owner=(nb*2u+(IsK?0u:1u))&(peers-1);
  // HPOC_DSM_DMA_BODY
  const bool one_owner=w.cluster_method==1;
  if (one_owner && rank!=owner) return;
  constexpr unsigned fragments=Rows*Dim/8;
  const unsigned stride=one_owner?128:128*peers;
  const unsigned start=one_owner?tid:rank*128+tid;
  const uint8_t* packed=IsK?w.packed_k:w.packed_v;
  for (unsigned f=start; f<fragments; f+=stride) {
    const unsigned row=f/(Dim/8), col=f%(Dim/8)*8;
    const unsigned history_row=nb*Rows+row;
    const auto* rec=packed+(int64_t(user)*w.blocks+history_row/64)*w.record_bytes;
    const auto* codes=rec+(head*64+(history_row&63))*Dim+col;
    const auto* scales=reinterpret_cast<float const*>(rec+w.heads*64*Dim)+head*64+(history_row&63);
    unsigned lo,hi;
    float scale;
    asm volatile("ld.global.cg.v2.u32 {%0,%1},[%2];":"=r"(lo),"=r"(hi):"l"(codes):"memory");
    asm volatile("ld.global.cg.f32 %0,[%1];":"=f"(scale):"l"(scales):"memory");
    const uint4 value=make_uint4(decode_pair(lo,scale),decode_pair(lo>>16,scale),
                                 decode_pair(hi,scale),decode_pair(hi>>16,scale));
    for (unsigned peer=0; peer<peers; ++peer) {
      unsigned dest_slot=exchange.slots[peer];
      unsigned dst;
      if constexpr (IsK) dst=cute::cast_smem_ptr_to_uint(&smem(row,col,dest_slot));
      else dst=cute::cast_smem_ptr_to_uint(&smem(col,row,dest_slot));
      unsigned remote=dsm_map(dst,peer);
      unsigned barrier=dsm_map(barrier_base+dest_slot*sizeof(uint64_t),peer);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0],{%1,%2,%3,%4},[%5];"
          ::"r"(remote),"r"(value.x),"r"(value.y),"r"(value.z),"r"(value.w),"r"(barrier):"memory");
    }
  }
}
