// Each cluster has N/2 query owners and N/2 decode-only CTAs. Helpers retain
// six decoded BF16 panels in their own shared memory. Owners never wait for
// a helper's tag; a miss decodes the physically ready FP8 tile in its own CTA.
constexpr unsigned RingSize=6;
constexpr unsigned RingHeader=256;
constexpr unsigned RingBytes=32768;
struct HelperHeader {
  unsigned published[RingSize];
  unsigned action;
};

template<int Rows,int Dim, class Params>
__device__ __noinline__ void ring_producer(const Params& p, unsigned char* raw,
    unsigned consumed_address) {
  const auto& w=p.wire;
  unsigned tid=threadIdx.x, rank=cute::block_rank_in_cluster(), size=w.cluster_size, owners=size/2;
  int tiles=w.blocks*64/Rows;
  int group=(blockIdx.x/size)*owners/8, user=group/w.heads, head=group%w.heads;
  auto& hdr=*reinterpret_cast<HelperHeader*>(raw);
  unsigned helper=rank-owners;
  for(unsigned panel=helper;panel<2u*tiles;panel+=owners) {
    unsigned visited=panel/2, nb=tiles-1-visited;
    unsigned fraction=w.shared_eighths&15, pattern=w.shared_eighths>>4;
    unsigned chosen=(tiles*fraction+7)/8;
    bool share=pattern==1?visited<chosen:pattern==2?visited>=tiles-chosen:
               ((nb*5u)&7u)<fraction;
    if(!share) continue;
    unsigned seq=panel+1, slot=(panel/owners)%RingSize;
    if(tid==0) {
      // Observe all real owners before overwriting an older generation, even
      // when the previous image had no consumer hits. An owner that inlined
      // its input marks that selected plane consumed too.
      unsigned previous=hdr.published[slot];
      bool prepare=false;
      for(;;) {
        unsigned slowest=~0u;
        for(unsigned peer=0;peer<owners;++peer) {
          unsigned remote=dsm_map(consumed_address,peer), step;
          asm volatile("ld.acquire.cluster.shared::cluster.u32 %0,[%1];":"=r"(step):"r"(remote):"memory");
          slowest=min(slowest,step);
        }
        if(slowest>=seq) break;
        if(slowest>=previous) {
          int mode=p.kv_wait_mode&63;
          if(mode==0 || ((mode==4 || mode==5) && window_ready(p,nb*Rows))) prepare=true;
          else if(mode==1) {
            uint32_t got;
            asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(got):"l"(p.kv_ready):"memory");
            prepare=got>=*p.kv_seq;
          }
          // Modes whose specialized prologue cannot be run from this helper
          // retain the native target-CTA gate and inline history decode.
          if(prepare || (mode!=1 && mode!=4 && mode!=5)) break;
        }
        __nanosleep(48);
      }
      hdr.action=prepare;
    }
    __syncthreads();
    if(hdr.action) {
      auto* dst=reinterpret_cast<uint4*>(raw+RingHeader+RingBytes*slot);
      for(unsigned f=tid; f<Rows*Dim/8; f+=blockDim.x) {
        unsigned row=f/(Dim/8), col=(f%(Dim/8))*8;
        dst[f]=window_fragment<Dim>(p,!(panel&1),user,head,nb*Rows+row,col);
      }
      asm volatile("fence.acq_rel.cluster;":::"memory");
      __syncthreads();
      if(tid==0) {
        unsigned tag=cute::cast_smem_ptr_to_uint(&hdr.published[slot]);
        asm volatile("st.release.cluster.shared::cta.u32 [%0],%1;"::"r"(tag),"r"(seq):"memory");
        if(w.stats) atomicAdd(w.stats+4,1ull);
      }
    }
    __syncthreads();
  }
}

template<bool IsK,int Dim,int Rows,class Smem,class Params>
__device__ __noinline__ void ring_consumer(const Params& p, Smem smem, int stage,
    int nb,int user,int head,ClusterExchange& exchange,unsigned char* raw) {
  auto const& w=p.wire;
  unsigned tid=threadIdx.x, owners=w.cluster_size/2;
  unsigned panel=2*(w.blocks*64/Rows-1-nb)+(IsK?0:1);
  unsigned helper=owners+(panel%owners), slot=(panel/owners)%RingSize;
  if(tid==0) {
    auto* hdr=reinterpret_cast<HelperHeader*>(raw);
    unsigned tag=dsm_map(cute::cast_smem_ptr_to_uint(&hdr->published[slot]),helper), seen;
    asm volatile("ld.acquire.cluster.shared::cluster.u32 %0,[%1];":"=r"(seen):"r"(tag):"memory");
    exchange.slots[0]=(seen==panel+1);
    if(w.stats) atomicAdd(w.stats+(seen==panel+1?2:3),1ull);
  }
  producer_sync();
  bool hit=exchange.slots[0];
  unsigned src=dsm_map(cute::cast_smem_ptr_to_uint(raw+RingHeader+slot*RingBytes),helper);
  for(unsigned f=tid; f<Rows*Dim/8; f+=128) {
    unsigned row=f/(Dim/8),col=(f%(Dim/8))*8;
    uint4 x;
    if(hit) {
      asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3},[%4];"
            :"=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w):"r"(src+16*f):"memory");
    } else {
      x=window_fragment<Dim>(p,IsK,user,head,nb*Rows+row,col);
    }
    if constexpr(IsK) *reinterpret_cast<uint4*>(&smem(row,col,stage))=x;
    else *reinterpret_cast<uint4*>(&smem(col,row,stage))=x;
  }
  cutlass::arch::fence_view_async_shared();
  asm volatile("fence.acq_rel.cluster;":::"memory");
  producer_sync();
  if(tid==0){
    unsigned progress=cute::cast_smem_ptr_to_uint(&exchange.consumed), seq=panel+1;
    asm volatile("st.release.cluster.shared::cta.u32 [%0],%1;"::"r"(progress),"r"(seq):"memory");
  }
}
