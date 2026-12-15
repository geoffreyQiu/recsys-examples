// A decode-only CTA pushes fully swizzled BF16 directly into the consumer's
// acquired native K/V stages. The sender needs the owner's fresh destination
// and barrier, not a rendezvous between the output CTAs.
template<bool IsK,class Smem,class Pipe,class State>
__device__ __forceinline__ void post_push(Smem smem,Pipe& pipe,State state,
    unsigned panel,ClusterExchange& exchange) {
  pipe.producer_acquire(state);
  auto& req=exchange.requests[panel&7u];
  req.destination=cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(smem.data()) + state.index()*(RingBytes/2));
  req.barrier=cute::cast_smem_ptr_to_uint(pipe.producer_get_barrier(state));
  unsigned address=cute::cast_smem_ptr_to_uint(&req.tag);
  asm volatile("st.release.cluster.shared::cta.u32 [%0],%1;"::"r"(address),"r"(panel+1):"memory");
}

template<class Ktraits,class Params>
__device__ __noinline__ void push_producer(const Params& p,unsigned char* raw,ClusterExchange& ex){
  constexpr unsigned Rows=Ktraits::kBlockN, Dim=Ktraits::kHeadDim;
  static_assert(Rows*Dim*2==RingBytes && Ktraits::kStages==2);
  const auto& w=p.wire;
  unsigned tid=threadIdx.x, rank=cute::block_rank_in_cluster(), owners=w.cluster_size/2;
  unsigned tiles=w.blocks*64/Rows, group=(blockIdx.x/w.cluster_size)*owners/8;
  unsigned user=group/w.heads, head=group%w.heads;
  for(unsigned panel=rank-owners;panel<2*tiles;panel+=owners){
    unsigned visited=panel/2, nb=tiles-1-visited;
    unsigned fraction=w.shared_eighths&15, pattern=w.shared_eighths>>4, chosen=(tiles*fraction+7)/8;
    bool active=pattern==1?visited<chosen:pattern==2?visited>=tiles-chosen:((nb*5u)&7u)<fraction;
    if(!active) continue;
    unsigned slot=(panel/owners)%RingSize;
    unsigned address=cute::cast_smem_ptr_to_uint(&ex.requests[panel&7u]);
    auto* image=raw+RingHeader+RingBytes*slot;
    // On reuse, every owner's acquisition of this panel's native slot proves
    // its previous DMA from this source image has retired. Ring generations
    // are 6*owners planes apart, always same parity and >2 native stages.
    // A posted request also proves that the native wire gate already passed.
    if(tid<owners){
      int mode=p.kv_wait_mode&63;
      bool valid=mode==0 || ((mode==4 || mode==5) && window_ready(p,nb*Rows));
      if(panel>=RingSize*owners || !valid){
        unsigned remote=dsm_map(address,tid), tag;
        do {asm volatile("ld.acquire.cluster.shared::cluster.u32 %0,[%1];":"=r"(tag):"r"(remote):"memory");}while(tag!=panel+1);
      }
    }
    __syncthreads();
    auto& native=*reinterpret_cast<typename Ktraits::SharedStorage*>(raw);
    auto sk=cute::make_tensor(cute::make_smem_ptr(native.smem_k.data()),typename Ktraits::SmemLayoutK{});
    auto sv=cute::make_tensor(cute::make_smem_ptr(native.smem_v.data()),typename Ktraits::SmemLayoutVt{});
    unsigned kbase=cute::cast_smem_ptr_to_uint(native.smem_k.data());
    unsigned vbase=cute::cast_smem_ptr_to_uint(native.smem_v.data());
    for(unsigned f=tid;f<Rows*Dim/8;f+=blockDim.x){
      unsigned row=f/(Dim/8),col=(f%(Dim/8))*8;
      uint4 v=window_fragment<Dim>(p,!(panel&1),user,head,nb*Rows+row,col);
      // CuTe applies its SM90 swizzle to a shared-memory *address*. Derive
      // physical offsets at the consumer's actual native stage bases: the
      // private image's header gives it a different absolute swizzle phase.
      unsigned off=!(panel&1)?cute::cast_smem_ptr_to_uint(&sk(row,col,0))-kbase:
                              cute::cast_smem_ptr_to_uint(&sv(col,row,0))-vbase;
      *reinterpret_cast<uint4*>(image+off)=v;
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
    if(tid<owners){
      unsigned remote=dsm_map(address,tid), tag, dst, bar;
      do {asm volatile("ld.acquire.cluster.shared::cluster.u32 %0,[%1];":"=r"(tag):"r"(remote):"memory");}while(tag!=panel+1);
      asm volatile("ld.shared::cluster.u32 %0,[%1];":"=r"(dst):"r"(remote+4):"memory");
      asm volatile("ld.shared::cluster.u32 %0,[%1];":"=r"(bar):"r"(remote+8):"memory");
      unsigned src=cute::cast_smem_ptr_to_uint(image);
      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
            ::"r"(dsm_map(dst,tid)),"r"(src),"r"(RingBytes),"r"(dsm_map(bar,tid)):"memory");
      if(!tid && w.stats) atomicAdd(w.stats+4,1ull);
    }
    __syncthreads();
  }
}
