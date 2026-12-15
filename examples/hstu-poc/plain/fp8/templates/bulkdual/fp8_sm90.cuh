// The wire record has 64 history rows, then FP32 scales. K and V use
// independent records and scales. The decoded tile occupies the same BF16
// shared-memory layout as its TMA-loaded counterpart.
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace hpoc_wire {
struct History {
  const uint8_t *packed_k, *packed_v;
  const void *carrier_k, *carrier_v;
  int blocks, record_bytes, heads, group_shift;
};

__device__ __forceinline__ void producer_sync() {
  if constexpr (HPOC_DECODE_THREADS == 32) {
    __syncwarp();
  } else {
    cutlass::arch::NamedBarrier::sync(HPOC_DECODE_THREADS, 7); // ProducerWG
  }
}

__device__ __forceinline__ unsigned decode_pair(unsigned short x, float scale) {
  unsigned halves;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(x));
  // Preserve subnormal BF16 history values under the baseline's --use_fast_math.
  float a, b;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(a) :
      "f"(__half2float(__ushort_as_half(halves & 0xffff))), "f"(scale));
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(b) :
      "f"(__half2float(__ushort_as_half(halves >> 16))), "f"(scale));
  unsigned result;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(result) : "f"(a), "f"(b));
  return result;
}

template<bool IsK, int Dim, int Rows, class Smem, class Params>
__device__ __forceinline__ void stage(Params const& params, Smem smem,
    int slot, int block, int user, int head, int history, int length, int offset, uint8_t* wire_scratch) {
// The even history bulk has no BF16 candidate lanes. Iterate down columns
// of 16 wire values. Successive visits by one worker differ by an integral
// number of 8-row, 1024-byte GMMA atoms. SW128 repeats every 1024 bytes.
if constexpr (HPOC_DECODE_THREADS == 128 &&
              ((Rows == 64 && Dim == 256) || (Rows == 128 && Dim == 128))) {
  const auto& wire = params.wire;
  const unsigned start = static_cast<unsigned>(block) * Rows;
  if (start + Rows <= static_cast<unsigned>(history) && !(wire.record_bytes & 15)) {
    constexpr unsigned cols = Dim / 16;
    constexpr unsigned row_step = HPOC_DECODE_THREADS / cols;
    static_assert(row_step % 8 == 0);
    const unsigned row0 = threadIdx.x / cols;
    const unsigned col = (threadIdx.x % cols) * 16;
    auto address = [&](unsigned row, unsigned dim, unsigned stage_slot) {
      if constexpr (IsK) return cute::cast_smem_ptr_to_uint(&smem(row, dim, stage_slot));
      else return cute::cast_smem_ptr_to_uint(&smem(dim, row, stage_slot));
    };
    // CuTe supplies the actual base, stage, K/V ordering and swizzle phase.
    // Only the per-iteration stride is factored out of the tile loop.
    const unsigned step_bytes = (address(8, 0, 0) - address(0, 0, 0)) * (row_step / 8);
    unsigned dst_lo = address(row0, col, static_cast<unsigned>(slot));
    unsigned dst_hi = address(row0, col + 8, static_cast<unsigned>(slot));
    const uint8_t* plane = IsK ? wire.packed_k : wire.packed_v;
    const uint8_t* tile = plane + (int64_t(user) * wire.blocks + start / 64) * wire.record_bytes;
    auto store_eight = [&](unsigned dst, unsigned lo, unsigned hi, float scale) {
      const unsigned a = decode_pair(lo & 0xffff, scale);
      const unsigned b = decode_pair(lo >> 16, scale);
      const unsigned c = decode_pair(hi & 0xffff, scale);
      const unsigned d = decode_pair(hi >> 16, scale);
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                   : : "r"(dst), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
    };
    constexpr unsigned elements = Rows * Dim;
    static_assert(elements == 16384 && Rows % 64 == 0);
    constexpr unsigned stride = elements + 128*sizeof(float);
    const unsigned tid = threadIdx.x;
    const unsigned sg = wire.group_shift;
    const unsigned scales_per_record = 64 >> sg;
    const unsigned scale_bytes = scales_per_record * sizeof(float);
    const bool bulk_scales = scale_bytes >= 16;
    uint8_t* const wire_dst = IsK ? wire_scratch : wire_scratch + stride;
    const unsigned scratch = cute::cast_smem_ptr_to_uint(wire_dst);
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    auto* const barriers = reinterpret_cast<uint64_t*>(wire_scratch + 2*stride);
    if constexpr (IsK) {
      // tile_wait covers K and V. Land the V record in producer-private storage;
      // the original producer_acquire still protects the BF16 V staging slot.
      if (tid == 0) {
        Barrier::init(barriers, 1);
        Barrier::init(barriers + 1, 1);
        cutlass::arch::fence_barrier_init();
        cutlass::arch::fence_view_async_shared();
        auto issue = [&](const uint8_t* src_tile, uint8_t* dst, uint64_t* bar) {
          const unsigned expected = elements + (bulk_scales ? (Rows/64)*scale_bytes : 0u);
          Barrier::arrive_and_expect_tx(bar, expected);
          #pragma unroll
          for (unsigned i = 0; i < Rows/64; ++i) {
            const uint8_t* rec = src_tile + i*wire.record_bytes;
            const uint8_t* codes = rec + static_cast<unsigned>(head)*64*Dim;
            cute::SM90_BULK_COPY_G2S::copy(codes, bar, dst + i*64*Dim, 64*Dim);
            if (bulk_scales) {
              const uint8_t* scales = rec + wire.heads*64*Dim + head*scale_bytes;
              cute::SM90_BULK_COPY_G2S::copy(scales, bar, dst + elements + i*scale_bytes, scale_bytes);
            }
          }
        };
        issue(tile, wire_scratch, barriers);
        const uint8_t* vtile = wire.packed_v + (int64_t(user)*wire.blocks + start/64)*wire.record_bytes;
        issue(vtile, wire_scratch + stride, barriers + 1);
      }
    }
    if (!bulk_scales && tid < (Rows >> sg)) {
      const unsigned r = tid << sg;
      const uint8_t* rec = tile + (r >> 6)*wire.record_bytes;
      const float* sp = reinterpret_cast<const float*>(rec + wire.heads*64*Dim)
                        + head*scales_per_record + ((r & 63) >> sg);
      float scale;
      asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(scale) : "l"(sp) : "memory");
      asm volatile("st.shared.f32 [%0], %1;" : : "r"(scratch + elements + tid*4),
                   "f"(scale) : "memory");
    }
    if (tid == 0) {
      auto* bar = IsK ? barriers : barriers + 1;
      Barrier::wait(bar, 0);
      Barrier::invalidate(bar);
    }
    hpoc_wire::producer_sync();
    #pragma unroll 1
    for (unsigned r = row0; r < Rows; r += row_step) {
      unsigned x,y,z,t;
      float scale;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(x), "=r"(y), "=r"(z), "=r"(t)
                   : "r"(scratch + r*Dim + col) : "memory");
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(scale)
                   : "r"(scratch + elements + ((r >> sg)*4)) : "memory");
      store_eight(dst_lo,x,y,scale);
      store_eight(dst_hi,z,t,scale);
      dst_lo += step_bytes;
      dst_hi += step_bytes;
    }
    cutlass::arch::fence_view_async_shared();
    return;
  }
}

  auto const& w = params.wire;
  const uint8_t* packed = IsK ? w.packed_k : w.packed_v;
  constexpr int vec = 8;
  constexpr int columns = Dim / vec;
  for (int i = threadIdx.x; i < Rows * columns; i += HPOC_DECODE_THREADS) {
    const int r = i / columns, d = (i % columns) * vec, pos = block * Rows + r;
    uint4 decoded = {};
    if (pos < history) {
      const uint8_t* rec = packed + (int64_t(user) * w.blocks + pos / 64) * w.record_bytes;
      const int local = pos % 64;
      const uint8_t* src = rec + (head * 64 + local) * Dim + d;
      const float* sp = reinterpret_cast<const float*>(rec + w.heads * 64 * Dim)
                        + head * (64 >> w.group_shift) + (local >> w.group_shift);
      // Bypass stale L1 lines when a different request's GPUDirect write
      // reuses the graph's destination. Aligned word loads work for every
      // scale group, including a record padded by only a single FP32.
      unsigned x, y;
      if ((w.record_bytes & 7) == 0) {
        asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                     : "=r"(x), "=r"(y) : "l"(src) : "memory");
      } else {
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(x) : "l"(src) : "memory");
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(y) : "l"(src + 4) : "memory");
      }
      float scale;
      asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(scale) : "l"(sp) : "memory");
      decoded = make_uint4(decode_pair(x & 65535, scale), decode_pair(x >> 16, scale),
                           decode_pair(y & 65535, scale), decode_pair(y >> 16, scale));
    } else if (pos < length) {
      // Only mixed history/candidate boundary tiles use this case. Whole
      // candidate tiles continue to use the original BF16 TMA below.
      auto p = static_cast<uint16_t const*>(IsK ? w.carrier_k : w.carrier_v);
      int64_t index;
      if constexpr (IsK) index = params.layout_K(offset + pos, d, head);
      else index = params.layout_V(d, offset + pos, head);
      decoded = *reinterpret_cast<uint4 const*>(p + index);
    }
    if constexpr (IsK) *reinterpret_cast<uint4*>(&smem(r, d, slot)) = decoded;
    else *reinterpret_cast<uint4*>(&smem(d, r, slot)) = decoded;
  }
  cutlass::arch::fence_view_async_shared();
}
}
