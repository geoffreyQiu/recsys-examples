// One bulk transfer for a contiguous head plane and its per-token scales.
// Called by a single issuing lane after the packed tile's real readiness wait.
template<int Dim, int Rows, class Params>
__device__ __forceinline__ void issue_twin_planes(Params const& params, int block, int user, int head,
                                                   uint8_t* wire_scratch) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  constexpr unsigned bytes = Rows * Dim;
  constexpr unsigned stride = bytes + 128 * sizeof(float);
  auto* bars = reinterpret_cast<uint64_t*>(wire_scratch + 2*stride);
  Barrier::init(bars,1);
  Barrier::init(bars+1,1);
  cutlass::arch::fence_barrier_init();
  cutlass::arch::fence_view_async_shared();
  const auto& wire=params.wire;
  const unsigned block64 = block * (Rows/64);
  const size_t base = (int64_t(user)*wire.blocks + block64)*wire.record_bytes;
  #pragma unroll
  for (int plane=0; plane<2; ++plane) {
    auto* input = (plane ? wire.packed_v : wire.packed_k) + base;
    auto* stage = wire_scratch + plane*stride;
    auto* barrier = bars + plane;
    Barrier::arrive_and_expect_tx(barrier, bytes+Rows*sizeof(float));
    #pragma unroll
    for (int j=0; j<Rows/64; ++j) {
      auto* record = input+j*wire.record_bytes;
      cute::SM90_BULK_COPY_G2S::copy(record+head*64*Dim,barrier,stage+j*64*Dim,64*Dim);
      cute::SM90_BULK_COPY_G2S::copy(record+wire.heads*64*Dim+head*64*sizeof(float),
                                     barrier,stage+bytes+j*64*sizeof(float),64*sizeof(float));
    }
  }
}

// K and V each have their own warp team, original BF16 stage, TMA completion
// barrier and consumer barrier. Each warp publishes its own share of credit when
// all its stores are visible; the consumer sees READY only after every warp.
template<bool IsK, int WarpsK, int Dim, int Rows, class Smem, class Pipe, class State>
__device__ __forceinline__ void finish_twin_plane(Smem smem, Pipe& pipe, State state,
                                                   uint8_t* wire_scratch, uint32_t credit) {
  constexpr int TeamWarps=IsK ? WarpsK : (4-WarpsK);
  constexpr int DimVectors=Dim/16;
  constexpr int elements=Rows*Dim;
  constexpr int stride=elements+128*sizeof(float);
  const int lane=threadIdx.x%32;
  const int team_warp=threadIdx.x/32-(IsK ? 0 : WarpsK);
  const unsigned smem_slot=state.index();
  uint8_t* packed=wire_scratch+(IsK ? 0 : stride);
  auto* barrier=reinterpret_cast<uint64_t*>(wire_scratch+2*stride)+(IsK ? 0 : 1);
  if (team_warp==0 && lane==0) pipe.producer_acquire(state);
  // The SM90 forward reserves 4/5 for its persistent tile scheduler and 8..15
  // for the attention warp groups. 6/7 belong to future-architecture TMEM and
  // SM120 mainloops which cannot execute in this SM90a-only specialization.
  using Named = cutlass::arch::ReservedNamedBarriers;
  static_assert(int(Named::TmemAllocBarrier)==6 && int(Named::Sm120MainloopBarrier)==7
                && int(Named::FirstUserBarrier)==8);
  if constexpr (TeamWarps==1) __syncwarp();
  else if constexpr (IsK) asm volatile("bar.sync 6, %0;" :: "r"(TeamWarps*32) : "memory");
  else asm volatile("bar.sync 7, %0;" :: "r"(TeamWarps*32) : "memory");
  if (lane==0) cutlass::arch::ClusterTransactionBarrier::wait(barrier,0);
  __syncwarp();
  const unsigned base=cute::cast_smem_ptr_to_uint(packed);
  auto dest=[&](unsigned row,unsigned col) {
    if constexpr (IsK) return cute::cast_smem_ptr_to_uint(&smem(row,col,smem_slot));
    else return cute::cast_smem_ptr_to_uint(&smem(col,row,smem_slot));
  };
  auto put = [&](unsigned dst,unsigned x,unsigned y,float scale) {
    const unsigned a=decode_pair(x,scale), b=decode_pair(x>>16,scale);
    const unsigned c=decode_pair(y,scale), d=decode_pair(y>>16,scale);
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(dst),"r"(a),"r"(b),"r"(c),"r"(d):"memory");
  };
  // Derive both swizzled fragments from the canonical CuTe slot coordinates.
  for (unsigned vec=team_warp*32+lane; vec<elements/16; vec+=TeamWarps*32) {
    unsigned row=vec/DimVectors, col=(vec%DimVectors)*16;
    unsigned x,y,z,t;
    float scale;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 :"=r"(x),"=r"(y),"=r"(z),"=r"(t):"r"(base+vec*16):"memory");
    asm volatile("ld.shared.f32 %0, [%1];":"=f"(scale):"r"(base+elements+row*4):"memory");
    put(dest(row,col),x,y,scale);
    put(dest(row,col+8),z,t,scale);
  }
  cutlass::arch::fence_view_async_shared();
  __syncwarp();
  if (lane==0) {
    constexpr int warp_fragments=elements/(32*16);
    const int covered_fragments=warp_fragments/TeamWarps+(team_warp<warp_fragments%TeamWarps);
    const uint32_t share=covered_fragments*(credit/warp_fragments);
    cutlass::arch::ClusterTransactionBarrier::complete_transaction(pipe.producer_get_barrier(state),0,share);
  }
}
