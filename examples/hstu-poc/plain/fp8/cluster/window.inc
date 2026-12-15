// Store the reusable BF16 fragments for one plane per CTA in the same 32 KiB
// shared region used for packed ingress during local-only windows. Each cluster
// visits window start and end in history order; its independent candidate
// prologues and native attention pipeline slots do not have to agree.
template<class Params>
__device__ __forceinline__ bool window_ready(Params const& p, int first_row) {
  int mode=p.kv_wait_mode & 63;
  if (mode<=2) return true;   // Valid now, or gated on kernel/layer entry.
  if (mode==4 || mode==5) {
    int group=p.kv_wait_mode>>8;
    unsigned need=(p.wire.blocks*64-((p.kv_wait_mode&64)?0:first_row)+group-1)/group;
    unsigned long long current;
    if (mode==4)
      asm volatile("ld.acquire.sys.global.u64 %0,[%1];":"=l"(current):"l"(p.kv_ready):"memory");
    else
      asm volatile("ld.acquire.gpu.global.u64 %0,[%1];":"=l"(current):"l"(p.kv_ready):"memory");
    return unsigned(current>>32)==*p.kv_seq && unsigned(current)>=need;
  }
  return false; // Keep the original tile_wait and inline decode for other modes.
}

template<int Dim, class Params>
__device__ __forceinline__ uint4 window_fragment(Params const& p, bool k, int user,
    int head, int row, unsigned col) {
  const auto& w=p.wire;
  const auto* bank=k?w.packed_k:w.packed_v;
  const auto* rec=bank+(int64_t(user)*w.blocks+row/64)*w.record_bytes;
  const auto* codes=rec+(head*64+(row&63))*Dim+col;
  const auto* scales=reinterpret_cast<const float*>(rec+w.heads*64*Dim)+head*64+(row&63);
  unsigned x,y; float scale;
  asm volatile("ld.global.cg.v2.u32 {%0,%1},[%2];":"=r"(x),"=r"(y):"l"(codes):"memory");
  asm volatile("ld.global.cg.f32 %0,[%1];":"=f"(scale):"l"(scales):"memory");
  return make_uint4(decode_pair(x,scale),decode_pair(x>>16,scale),
                    decode_pair(y,scale),decode_pair(y>>16,scale));
}

template<bool IsK, int Dim, int Rows, class Smem, class Params>
__device__ __noinline__ void window_stage(const Params& p, Smem smem, int slot,
    int nb, int user, int head, int work_idx, uint8_t* scratch, ClusterExchange& exchange) {
  unsigned rank=cute::block_rank_in_cluster(), peers=p.wire.cluster_size;
  unsigned tid=threadIdx.x;
  int tiles=p.wire.blocks*64/Rows, width=peers/2;
  int visited=tiles-1-nb, window=visited/width, offset=visited%width;
  int first=nb+offset;
  bool first_k=IsK && !offset;
  bool last_v=!IsK && (offset==width-1 || !nb);
  unsigned tag=1+work_idx*p.wire.blocks+window;
  const unsigned local=cute::cast_smem_ptr_to_uint(scratch);
  if (first_k) {
    int assigned=first-int(rank/2);
    if (tid==0) exchange.slots[rank]=(assigned>=0 && window_ready(p,assigned*Rows));
    producer_sync();
    bool usable=exchange.slots[rank];
    if (usable) {
      for (unsigned f=tid; f<Rows*Dim/8; f+=128) {
        unsigned row=f/(Dim/8), col=(f%(Dim/8))*8;
        reinterpret_cast<uint4*>(scratch)[f]=window_fragment<Dim>(
            p,(rank&1u)==0,user,head,assigned*Rows+row,col);
      }
      asm volatile("fence.acq_rel.cluster;":::"memory");
    }
    producer_sync();
    unsigned mailbox=cute::cast_smem_ptr_to_uint(&exchange.ready[0]);
    if (tid==0) {
      if (usable && p.wire.stats) atomicAdd(p.wire.stats+4,1ull);
      unsigned announced=(tag<<1)|unsigned(usable);
      asm volatile("st.release.cluster.shared::cta.u32 [%0],%1;"::"r"(mailbox),"r"(announced):"memory");
    }
    if (tid<peers) {
      unsigned remote=dsm_map(mailbox,tid), covered;
      do {
        asm volatile("ld.acquire.cluster.shared::cluster.u32 %0,[%1];":"=r"(covered):"r"(remote):"memory");
      } while ((covered>>1)!=tag);
      exchange.slots[tid]=covered&1;
    }
    producer_sync();
  }
  int src_rank=2*offset+(IsK?0:1);
  bool hit=exchange.slots[src_rank];
  if (!tid && p.wire.stats) atomicAdd(p.wire.stats+(hit?2:3),1ull);
  unsigned remote=dsm_map(local,src_rank);
  for (unsigned f=tid; f<Rows*Dim/8; f+=128) {
    unsigned row=f/(Dim/8), col=f%(Dim/8)*8;
    uint4 value;
    if (hit) {
      asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3},[%4];"
          :"=r"(value.x),"=r"(value.y),"=r"(value.z),"=r"(value.w):"r"(remote+16*f):"memory");
    } else {
      // Early preview skipped this panel. Its ordinary tile_wait in the main
      // producer has now completed; no unread remote history can be consumed.
      value=window_fragment<Dim>(p,IsK,user,head,nb*Rows+row,col);
    }
    if constexpr (IsK) *reinterpret_cast<uint4*>(&smem(row,col,slot))=value;
    else *reinterpret_cast<uint4*>(&smem(col,row,slot))=value;
  }
  cutlass::arch::fence_view_async_shared();
  if (last_v) {
    asm volatile("fence.acq_rel.cluster;":::"memory");
    producer_sync();
    unsigned mailbox=cute::cast_smem_ptr_to_uint(&exchange.ready[1]);
    if (tid==0)
      asm volatile("st.release.cluster.shared::cta.u32 [%0],%1;"::"r"(mailbox),"r"(tag):"memory");
    if (tid<peers) {
      unsigned remote_mailbox=dsm_map(mailbox,tid), done;
      do {
        asm volatile("ld.acquire.cluster.shared::cluster.u32 %0,[%1];":"=r"(done):"r"(remote_mailbox):"memory");
      } while (done<tag);
    }
    producer_sync();
  }
}
