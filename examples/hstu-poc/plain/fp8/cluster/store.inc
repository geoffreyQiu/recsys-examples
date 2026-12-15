// Each producer decodes a stripe and stores directly into all native windows.
// One proxy fence and one transaction-credit per destination cover the stripe.
template<bool IsK,int Dim,int Rows,class Smem,class Params>
__device__ __noinline__ void store_stripe(const Params& p,Smem smem,int nb,int user,int head,
    ClusterExchange& ex,unsigned barrier_base){
  unsigned tid=threadIdx.x,rank=cute::block_rank_in_cluster(),peers=p.wire.cluster_size;
  unsigned base=cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(smem.data()));
  constexpr unsigned bytes=Rows*Dim*2;
  if(tid<peers) ex.store_dst[tid]=dsm_map(base+ex.slots[tid]*bytes,tid);
  producer_sync();
  auto const& w=p.wire;
  const auto* bank=IsK?w.packed_k:w.packed_v;
  for(unsigned f=rank*128+tid;f<Rows*Dim/8;f+=128*peers){
    unsigned row=f/(Dim/8),col=f%(Dim/8)*8,hrow=nb*Rows+row;
    const auto* rec=bank+(int64_t(user)*w.blocks+hrow/64)*w.record_bytes;
    const auto* codes=rec+(head*64+(hrow&63))*Dim+col;
    const auto* scales=reinterpret_cast<float const*>(rec+w.heads*64*Dim)+head*64+(hrow&63);
    unsigned lo,hi;float scale;
    asm volatile("ld.global.cg.v2.u32 {%0,%1},[%2];":"=r"(lo),"=r"(hi):"l"(codes):"memory");
    asm volatile("ld.global.cg.f32 %0,[%1];":"=f"(scale):"l"(scales):"memory");
    uint4 v=make_uint4(decode_pair(lo,scale),decode_pair(lo>>16,scale),decode_pair(hi,scale),decode_pair(hi>>16,scale));
    unsigned off;
    if constexpr(IsK) off=cute::cast_smem_ptr_to_uint(&smem(row,col,0))-base;
    else off=cute::cast_smem_ptr_to_uint(&smem(col,row,0))-base;
    for(unsigned peer=0;peer<peers;++peer){
      unsigned dst=ex.store_dst[peer]+off;
      asm volatile("st.shared::cluster.v4.b32 [%0],{%1,%2,%3,%4};"::"r"(dst),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
    }
  }
  asm volatile("fence.proxy.async.shared::cluster;\n\tfence.acq_rel.cluster;":::"memory");
  producer_sync();
  if(tid<peers){
    unsigned remote=dsm_map(barrier_base+ex.slots[tid]*sizeof(uint64_t),tid);
    asm volatile("mbarrier.complete_tx.shared::cluster.relaxed.cluster.b64 [%0],%1;"::"r"(remote),"r"(bytes/peers):"memory");
  }
}
