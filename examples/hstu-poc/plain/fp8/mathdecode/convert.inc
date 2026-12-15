// The native pipeline's empty barrier protects the CSA slot as well as the BF16
// stage. For half conversion the four independent packed segments fit in the
// existing 34 KiB (two K and two V stages); packed input and expanded output
// cannot overlap. Full conversion first snapshots all packed values into the
// consumer lanes' registers, then overwrites the native stage in place.
template<bool IsK,int D,int R,class S> __device__ __forceinline__ unsigned hist_address(S s,int stage,unsigned row,unsigned col){
  if constexpr(IsK) return cute::cast_smem_ptr_to_uint(&s(row,col,stage));
  else return cute::cast_smem_ptr_to_uint(&s(col,row,stage));
}
__device__ __forceinline__ void hist_store(unsigned dst,unsigned a,unsigned b,float scale){
  unsigned p=decode_pair(a,scale),q=decode_pair(a>>16,scale),r=decode_pair(b,scale),s=decode_pair(b>>16,scale);
  asm volatile("st.shared.v4.u32 [%0],{%1,%2,%3,%4};"::"r"(dst),"r"(p),"r"(q),"r"(r),"r"(s):"memory");
}
template<bool IsK,bool Half,int D,int R,class S>
__device__ __forceinline__ unsigned char* hist_storage(S smem,int slot,unsigned char* scratch){
  if constexpr(Half) return scratch+((IsK?0:2)+slot)*(8192+256);
  else return reinterpret_cast<unsigned char*>(cute::raw_pointer_cast(smem.data())+slot*R*D);
}
template<bool IsK,bool Half,int D,int R,class S,class Params>
__device__ __forceinline__ void supply(const Params& p,S smem,int slot,int nb,int user,int head,
        unsigned char* scratch,uint64_t* barrier){
  constexpr unsigned rows=Half?R/2:R;
  static_assert(R*D==16384 && (R==64 || R==128));
  constexpr unsigned bytes=rows*D,scalebytes=rows*4;
  auto const& w=p.wire;
  const auto* bank=IsK?w.packed_k:w.packed_v;
  const auto* tile=bank+(int64_t(user)*w.blocks+nb*(R/64))*w.record_bytes;
  auto* packed=hist_storage<IsK,Half,D,R>(smem,slot,scratch);
  if(threadIdx.x==0){
    constexpr unsigned chunk=rows<64?rows:64;
    #pragma unroll
    for(unsigned rr=0;rr<rows;rr+=chunk){
      const auto* rec=tile+(rr/64)*w.record_bytes;
      cute::SM90_BULK_COPY_G2S::copy(rec+head*64*D,barrier,packed+rr*D,chunk*D);
      cute::SM90_BULK_COPY_G2S::copy(rec+w.heads*64*D+head*64*4,barrier,packed+bytes+rr*4,chunk*4);
    }
  }
  if constexpr(Half){
    const unsigned col=(threadIdx.x%(D/16))*16;
    constexpr unsigned rowstep=128/(D/16);
    #pragma unroll 1
    for(unsigned row=rows+threadIdx.x/(D/16);row<R;row+=rowstep){
      auto* rec=tile+(row/64)*w.record_bytes;
      auto* c=rec+(head*64+(row&63))*D+col;
      auto* sc=reinterpret_cast<const float*>(rec+w.heads*64*D)+head*64+(row&63);
      unsigned x,y,z,t; float scale;
      asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(x),"=r"(y),"=r"(z),"=r"(t):"l"(c):"memory");
      asm volatile("ld.global.cg.f32 %0,[%1];":"=f"(scale):"l"(sc):"memory");
      hist_store(hist_address<IsK,D,R>(smem,slot,row,col),x,y,scale);
      hist_store(hist_address<IsK,D,R>(smem,slot,row,col+8),z,t,scale);
    }
    cutlass::arch::fence_view_async_shared();
    producer_sync();
  }
  if(threadIdx.x==0) cutlass::arch::ClusterTransactionBarrier::complete_transaction(barrier,0,2*R*D-bytes-scalebytes);
}

template<bool IsK,bool Half,int D,int R,class S>
__device__ __forceinline__ void expand(S smem,int slot,unsigned char* scratch,unsigned tid){
  constexpr unsigned rows=Half?R/2:R, workers=256, vectors=rows*D/16/workers;
  static_assert(vectors==2 || vectors==4);
  unsigned base=cute::cast_smem_ptr_to_uint(hist_storage<IsK,Half,D,R>(smem,slot,scratch));
  uint4 bits[vectors];float scales[vectors];
  #pragma unroll
  for(unsigned j=0;j<vectors;++j){
    unsigned vec=tid+j*workers,row=vec/(D/16);
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(bits[j].x),"=r"(bits[j].y),"=r"(bits[j].z),"=r"(bits[j].w):"r"(base+vec*16):"memory");
    asm volatile("ld.shared.f32 %0,[%1];":"=f"(scales[j]):"r"(base+rows*D+row*4):"memory");
  }
  if constexpr(!Half) asm volatile("bar.sync 6,256;":::"memory");
  #pragma unroll
  for(unsigned j=0;j<vectors;++j){
    unsigned vec=tid+j*workers,row=vec/(D/16),col=vec%(D/16)*16;
    hist_store(hist_address<IsK,D,R>(smem,slot,row,col),bits[j].x,bits[j].y,scales[j]);
    hist_store(hist_address<IsK,D,R>(smem,slot,row,col+8),bits[j].z,bits[j].w,scales[j]);
  }
  cutlass::arch::fence_view_async_shared();
  asm volatile("bar.sync 6,256;":::"memory");
}
