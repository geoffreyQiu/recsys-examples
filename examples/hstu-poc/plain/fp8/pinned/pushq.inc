// One warp sends ready BF16 images to the native slot of each owner. Decode
// threads can immediately move to another ring slot and need no round-trip
// for the current plane. The native empty-barrier reacquisition is the source
// retirement signal, independent for each owner and K/V plane.
struct QueueHeader { unsigned ready[6], posted[2][4]; };
__device__ __forceinline__ unsigned read_queue_word(const unsigned* addr){
  unsigned local=cute::cast_smem_ptr_to_uint(addr),v;
  asm volatile("ld.acquire.cta.shared::cta.u32 %0,[%1];":"=r"(v):"r"(local):"memory");
  return v;
}
__device__ __forceinline__ void write_queue_word(unsigned* addr,unsigned v){
  unsigned local=cute::cast_smem_ptr_to_uint(addr);
  asm volatile("st.release.cta.shared::cta.u32 [%0],%1;"::"r"(local),"r"(v):"memory");
}
template<class Ktraits,class Params>
__device__ __noinline__ void push_producer(const Params& p,unsigned char* raw,ClusterExchange& ex){
  constexpr unsigned Rows=Ktraits::kBlockN,Dim=Ktraits::kHeadDim;
  static_assert(Rows*Dim*2==RingBytes && Ktraits::kStages==2);
  const auto& w=p.wire;
  unsigned tid=threadIdx.x, rank=cute::block_rank_in_cluster(), owners=w.cluster_size/2;
  unsigned tiles=w.blocks*64/Rows, group=(blockIdx.x/w.cluster_size)*owners/8;
  unsigned user=group/w.heads,head=group%w.heads;
  auto& hdr=*reinterpret_cast<QueueHeader*>(raw);
  if(tid<6) hdr.ready[tid]=0;
  if(tid<8) hdr.posted[tid/4][tid%4]=0;
  __syncthreads();
  auto selected=[&](unsigned n,unsigned age){
    unsigned fraction=w.shared_eighths&15,pattern=w.shared_eighths>>4,chosen=(tiles*fraction+7)/8;
    return pattern==1?age<chosen:pattern==2?age>=tiles-chosen:((n*5u)&7u)<fraction;
  };
  if(tid<32){
    if(tid>=owners)return;
    // All useful work is in the polling loop, allowing one lane (peer) to
    // send immediately even when another lane still awaits its request.
    unsigned panel=rank-owners;
    bool posted=false;
    while(panel<2*tiles){
      unsigned visited=panel/2, nb=tiles-1-visited;
      if(!selected(nb,visited)){panel+=owners;continue;}
      unsigned slot=(panel/owners)%RingSize,seq=panel+1;
      unsigned req=dsm_map(cute::cast_smem_ptr_to_uint(&ex.requests[panel&7u]),tid);
      if(!posted){
        unsigned tag;
        asm volatile("ld.acquire.cluster.shared::cluster.u32 %0,[%1];":"=r"(tag):"r"(req):"memory");
        if(tag==seq){write_queue_word(&hdr.posted[panel&1][tid],seq);posted=true;}
      }
      if(posted && read_queue_word(&hdr.ready[slot])==seq){
        unsigned dst,bar;
        asm volatile("ld.shared::cluster.u32 %0,[%1];":"=r"(dst):"r"(req+4):"memory");
        asm volatile("ld.shared::cluster.u32 %0,[%1];":"=r"(bar):"r"(req+8):"memory");
        unsigned src=cute::cast_smem_ptr_to_uint(raw+RingHeader+slot*RingBytes);
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
               ::"r"(dsm_map(dst,tid)),"r"(src),"r"(RingBytes),"r"(dsm_map(bar,tid)):"memory");
        panel+=owners;
        posted=false;
      }
    }
    return;
  }
  unsigned worker=tid-32, nworkers=blockDim.x-32;
  auto& native=*reinterpret_cast<typename Ktraits::SharedStorage*>(raw);
  auto sk=cute::make_tensor(cute::make_smem_ptr(native.smem_k.data()),typename Ktraits::SmemLayoutK{});
  auto sv=cute::make_tensor(cute::make_smem_ptr(native.smem_v.data()),typename Ktraits::SmemLayoutVt{});
  unsigned kbase=cute::cast_smem_ptr_to_uint(native.smem_k.data());
  unsigned vbase=cute::cast_smem_ptr_to_uint(native.smem_v.data());
  for(unsigned panel=rank-owners;panel<2*tiles;panel+=owners){
    unsigned age=panel/2,nb=tiles-1-age;
    if(!selected(nb,age))continue;
    unsigned slot=(panel/owners)%RingSize,seq=panel+1;
    if(!worker){
      unsigned old=read_queue_word(&hdr.ready[slot]);
      int mode=p.kv_wait_mode&63;
      bool valid=false,retired=false;
      do{
        valid|=mode==0 || ((mode==4 || mode==5) && window_ready(p,nb*Rows));
        retired=true;
        for(unsigned peer=0;peer<owners;++peer){
          unsigned progress=read_queue_word(&hdr.posted[panel&1][peer]);
          // An owner can post this plane only after acquiring the next native
          // stage. Four plane indices advance both K and V through two stages.
          retired&=(!old || progress>=old+4);
          valid|=progress>=seq;
        }
      }while(!valid || !retired);
    }
    asm volatile("bar.sync 1,%0;"::"r"(nworkers):"memory");
    auto* image=raw+RingHeader+slot*RingBytes;
    for(unsigned f=worker;f<Rows*Dim/8;f+=nworkers){
      unsigned row=f/(Dim/8),col=f%(Dim/8)*8;
      uint4 v=window_fragment<Dim>(p,!(panel&1),user,head,nb*Rows+row,col);
      unsigned off=!(panel&1)?cute::cast_smem_ptr_to_uint(&sk(row,col,0))-kbase:
                              cute::cast_smem_ptr_to_uint(&sv(col,row,0))-vbase;
      *reinterpret_cast<uint4*>(image+off)=v;
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    asm volatile("bar.sync 1,%0;"::"r"(nworkers):"memory");
    if(!worker){
      write_queue_word(&hdr.ready[slot],seq);
      if(w.stats)atomicAdd(w.stats+4,1ull);
    }
    asm volatile("bar.sync 1,%0;"::"r"(nworkers):"memory");
  }
}
