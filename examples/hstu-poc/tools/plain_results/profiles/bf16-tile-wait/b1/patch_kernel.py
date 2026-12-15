"""Apply the B1/H4096 S/M/L trace to a private copy of the dense-wait attention source.

An extended trace tensor is a 2-D array of WIDTH uint64 words per layer. The first
four words remain ABI-compatible with the campaign trace. Set word 4 to MAGIC
only for layers whose complete physical schedule is wanted. Pass nullptr for
untraced launches; any non-null pointer passed to this private binary must have
at least five accessible words. GPU timestamp values are in globaltimer ns.
"""

import argparse
from pathlib import Path


MAGIC = 0x4D345731
USERS = 1
HEADS = 8
Q_BLOCKS = 2
N_BLOCKS = 68  # 64 history blocks and up to 4 candidate blocks
GROUPS = 3  # space for three consumer warpgroups, two are used at this shape
PRODUCER_HEADER = 5  # hardware SM, CUDA block x/y/z, elected producer thread index
PRODUCER_TILE_WORDS = 5  # full check begin/end, blocked poll begin/end, poll count
PRODUCER_WORDS = PRODUCER_HEADER + PRODUCER_TILE_WORDS * N_BLOCKS
GROUP_WORDS = 6 + 8 * N_BLOCKS
WORK_WORDS = PRODUCER_WORDS + GROUPS * GROUP_WORDS
WIDTH = 8 + USERS * HEADS * Q_BLOCKS * WORK_WORDS


def one(source, old, new):
    matches = source.count(old)
    if matches != 1:
        raise ValueError(f"Expected one source anchor, found {matches}: {old[:100]!r}")
    return source.replace(old, new)


def rewrite_section(source, begin, end, rewrite):
    if source.count(begin) != 1:
        raise ValueError(f"Ambiguous start of section: {begin!r}")
    start = source.index(begin)
    stop = source.index(end, start + len(begin))
    return source[:start] + rewrite(source[start:stop]) + source[stop:]


# Each location has a single writer. Only one producer lane is elected by the
# unmodified mainloop, and only the leading consumer lane of each warpgroup logs.
HELPERS = r"""
__device__ __forceinline__ unsigned long long hpoc_phase_time() {
  unsigned long long value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
  return value;
}
__device__ __forceinline__ unsigned long long* hpoc_work_trace(
    unsigned long long* tr, int b, int h, int q) {
  if (!tr || b < 0 || b >= 1 || h < 0 || h >= 8 || q < 0 || q >= 2 ||
      tr[4] != @MAGIC@ull) return nullptr;
  return tr + 8 + ((b * 8 + h) * 2 + q) * @WORK@;
}
__device__ __forceinline__ void hpoc_mma_mark(
    unsigned long long* wg, int n, int phase) {
  if (wg && unsigned(n) < @N@)
    wg[6 + 8 * n + phase] = hpoc_phase_time();
}
"""
HELPERS = (HELPERS.replace("@MAGIC@", hex(MAGIC)).replace("@WORK@", str(WORK_WORDS))
           .replace("@N@", str(N_BLOCKS)))


def instrument_mma(source):
    source = one(source, "      int m_block,\n", "      int m_block,\n      unsigned long long* hpoc_wg,\n")
    source = one(source, "    int n_block = n_block_max - 1;", "    int hpoc_previous_k = -1;\n    int n_block = n_block_max - 1;")

    # A token returned by try_wait alone cannot distinguish immediate readiness from
    # readiness reached during the instruction's optional suspension. The warpgroup
    # leader observes the stage with nonblocking mbarrier.test_wait first, then joins
    # the original try_wait/wait. Other lanes execute their normal sequence.
    consumer_end = """      pipeline.consumer_wait(smem_pipe_read, barrier_token);
    };"""
    source = one(source, consumer_end, consumer_end + """
    auto hpoc_wait_stage = [&](auto& pipeline, auto& smem_pipe_read, int nb, int offset) {
      auto* slot = hpoc_wg && unsigned(nb) < @N@ ? hpoc_wg + 6 + 8 * nb + offset : nullptr;
      unsigned long long blocked_at = 0;
      if (slot && pipeline.consumer_test_wait(smem_pipe_read) == cutlass::BarrierStatus::WaitAgain) {
        blocked_at = hpoc_phase_time();
      }
      consumer_wait(pipeline, smem_pipe_read);
      if (slot) {
        // 1/0 means checked and ready; untouched zero slots diagnose a missed hook.
        const auto done = blocked_at ? hpoc_phase_time() : 0ull;
        slot[0] = blocked_at ? blocked_at : 1ull;
        slot[1] = done;
      }
    };""".replace("@N@", str(N_BLOCKS)))

    def waits(part, key=None, value=None):
        for pipe, index, offset in (("k", key, 4), ("v", value, 6)):
            if index is not None:
                anchor = f"consumer_wait(pipeline_{pipe}, smem_pipe_read_{pipe});"
                part = one(part, anchor, f"hpoc_wait_stage(pipeline_{pipe}, smem_pipe_read_{pipe}, {index}, {offset});")
        return part

    qk = "flash::gemm</*zero_init=*/!Has_rab, /*wg_wait=*/-1>("
    pv = "flash::gemm</*zero_init=*/false, /*wg_wait=*/-1>("

    def prologue(part):
        part = waits(part, key="n_block")
        part = one(part, "      " + qk, "      hpoc_mma_mark(hpoc_wg, n_block, 0);\n      " + qk)
        return one(part, "      warpgroup_wait<0>();", """      warpgroup_wait<0>();
      hpoc_mma_mark(hpoc_wg, n_block, 1);
      hpoc_previous_k = n_block;""")

    source = rewrite_section(source, "    if constexpr (IntraWGOverlap) {\n      if (Has_rab)",
                             "    if (work_idx != 0)", prologue)

    def interleaved(part):
        part = waits(part, key="n_block_next", value="hpoc_previous_k")
        part = one(part, "        " + qk, "        hpoc_mma_mark(hpoc_wg, n_block_next, 0);\n        " + qk)
        part = one(part, "        " + pv, "        hpoc_mma_mark(hpoc_wg, hpoc_previous_k, 2);\n        " + pv)
        part = one(part, "        warpgroup_wait<1>();", """        warpgroup_wait<1>();
        hpoc_mma_mark(hpoc_wg, n_block_next, 1);""")
        return one(part, "        warpgroup_wait<0>();", """        warpgroup_wait<0>();
        hpoc_mma_mark(hpoc_wg, hpoc_previous_k, 3);
        hpoc_previous_k = n_block_next;""")

    interleaved_start = """      auto fwd_step = [&](int n_block_valid, int masking_step) {
        int n_block_next ="""
    source = rewrite_section(source, interleaved_start, "      n_block = n_block_max - 1;", interleaved)
    source = one(source, "      consumer_wait(pipeline_v, smem_pipe_read_v);\n      " + pv,
                 "      hpoc_wait_stage(pipeline_v, smem_pipe_read_v, hpoc_previous_k, 6);\n      hpoc_mma_mark(hpoc_wg, hpoc_previous_k, 2);\n      " + pv)
    source = one(source, "      warpgroup_wait<0>();\n      pipeline_v.consumer_release(\n",
                 "      warpgroup_wait<0>();\n      hpoc_mma_mark(hpoc_wg, hpoc_previous_k, 3);\n      pipeline_v.consumer_release(\n")

    def sequential(part):
        part = waits(part, key="n_block", value="n_block")
        part = one(part, "        " + qk, "        hpoc_mma_mark(hpoc_wg, n_block, 0);\n        " + qk)
        part = one(part, "        " + pv, "        hpoc_mma_mark(hpoc_wg, n_block, 2);\n        " + pv)
        for pipe, event in (("k", 1), ("v", 3)):
            anchor = f"        warpgroup_wait<0>();\n        pipeline_{pipe}.consumer_release"
            part = one(part, anchor, f"        warpgroup_wait<0>();\n        hpoc_mma_mark(hpoc_wg, n_block, {event});\n        pipeline_{pipe}.consumer_release")
        return part

    sequential_start = """      auto fwd_step = [&](int n_block_valid, int masking_step) {
        int n_block ="""
    return rewrite_section(source, sequential_start, "      n_block = n_block_max - 1;", sequential)


def instrument_mainloop(source):
    source = one(source, "// 4 warps\nstruct SmemTransposeFp8_64x64", HELPERS + "\n// 4 warps\nstruct SmemTransposeFp8_64x64")

    def producer(part):
        hook = "    auto tile_wait = [&](int nb) {"
        part = one(part, hook, f"""    unsigned long long* hpoc_producer = hpoc_work_trace(mainloop_params.kv_trace, bidb, bidh, m_block);
{hook}
      // Calls already run on the elected producer lane, before each K TMA load.
      auto* hpoc_slot = hpoc_producer && unsigned(nb) < {N_BLOCKS}
          ? hpoc_producer + {PRODUCER_HEADER} + {PRODUCER_TILE_WORDS} * nb : nullptr;
      const auto hpoc_entered = hpoc_slot ? hpoc_phase_time() : 0ull;
      unsigned long long hpoc_miss = 0, hpoc_ready = 0;
      int hpoc_polls = 0;""")
        def direct_rdma(mode4):
            return one(mode4, """              ++spins;
            } while (got < need);
            asm volatile("fence.proxy.async.global;" ::: "memory");""", """              ++spins;
              // Start on the first observed insufficient acquire result and keep subsequent polls unchanged.
              if (spins == 1 && hpoc_slot && got < need) hpoc_miss = hpoc_phase_time();
            } while (got < need);
            if (hpoc_miss) hpoc_ready = hpoc_phase_time();
            hpoc_polls = spins;
            asm volatile("fence.proxy.async.global;" ::: "memory");""")
        part = rewrite_section(part, "      if (kv_tile_mode == 4)", "      if (kv_tile_mode == 3)", direct_rdma)
        return one(part, "    };\n    int lane_predicate = cute::elect_one_sync();", """      if (hpoc_slot) {
        const auto ended = hpoc_phase_time();
        hpoc_slot[0] = hpoc_entered;
        hpoc_slot[1] = ended;
        hpoc_slot[2] = hpoc_miss;
        hpoc_slot[3] = hpoc_ready;
        hpoc_slot[4] = hpoc_polls;
      }
    };
    int lane_predicate = cute::elect_one_sync();
    if (hpoc_producer && lane_predicate) {
      unsigned int sm;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      hpoc_producer[0] = sm;
      hpoc_producer[1] = blockIdx.x;
      hpoc_producer[2] = blockIdx.y;
      hpoc_producer[3] = blockIdx.z;
      hpoc_producer[4] = threadIdx.x;
    }""")
    source = rewrite_section(source, "  CUTLASS_DEVICE void load(\n", "  CUTLASS_DEVICE void load_", producer)
    return rewrite_section(source, "  CUTLASS_DEVICE void mma(\n", "  CUTLASS_DEVICE void mma_fp8(\n", instrument_mma)


def instrument_kernel(source):
    entry = """      unsigned long long* hpoc_wg = nullptr;
      const int hpoc_consumer_thread = threadIdx.x - NumCopyThreads;
      if (hpoc_consumer_thread % 128 == 0 && hpoc_consumer_thread / 128 < @GROUPS@) {
        auto* hpoc_work = hpoc_work_trace(mainloop_params.kv_trace, bidb, bidh, m_block);
        if (hpoc_work) {
          hpoc_wg = hpoc_work + @PRODUCER@ + @STRIDE@ * (hpoc_consumer_thread / 128);
          unsigned int sm;
          asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
          hpoc_wg[0] = sm;
          hpoc_wg[1] = blockIdx.x;
          hpoc_wg[2] = blockIdx.y;
          hpoc_wg[3] = blockIdx.z;
          hpoc_wg[4] = hpoc_phase_time();
        }
      }
"""
    entry = (entry.replace("@PRODUCER@", str(PRODUCER_WORDS)).replace("@STRIDE@", str(GROUP_WORDS))
             .replace("@GROUPS@", str(GROUPS)))
    source = one(source, "      collective_mainloop.mma(\n", entry + "      collective_mainloop.mma(\n")
    source = one(source, "          m_block,\n          shared_storage,\n",
                 "          m_block,\n          hpoc_wg,\n          shared_storage,\n")
    return one(source, """          seqlen_traits_q);

      ++work_idx;
""", """          seqlen_traits_q);
      if (hpoc_wg) hpoc_wg[5] = hpoc_phase_time();

      ++work_idx;
""")


def patch(directory):
    header_dir = directory / "hstu_hopper"
    mainloop = header_dir / "mainloop_fwd_sm90_tma_gmma_ws.hpp"
    kernel = header_dir / "hstu_fwd_kernel.h"
    # Validate all edit anchors before either file is written.
    new_mainloop = instrument_mainloop(mainloop.read_text())
    new_kernel = instrument_kernel(kernel.read_text())
    mainloop.write_text(new_mainloop)
    kernel.write_text(new_kernel)


def decode_rows(row, gt, heads, history_blocks):
    """Decode one extended row. gt maps raw GPU globaltimer to relative host ns."""
    if len(row) != WIDTH or row[4] != MAGIC:
        raise ValueError("Invalid M4K physical trace width or magic")
    result = []
    for b in range(USERS):
        for h in range(heads):
            for q in range(Q_BLOCKS):
                work = 8 + ((b * HEADS + h) * Q_BLOCKS + q) * WORK_WORDS
                sm, bx, by, bz, thread_x = row[work:work + PRODUCER_HEADER]
                if not 0 <= thread_x < 32:
                    raise ValueError(f"KV progress observed outside the producer's issuing warp at {(b,h,q)}")
                producer = dict(sm=sm, block=[bx, by, bz], thread_x=thread_x, warpgroup=0)
                checks = []
                for n in range(N_BLOCKS):
                    offset = work + PRODUCER_HEADER + PRODUCER_TILE_WORDS * n
                    start, end, miss, ready, polls = row[offset:offset + PRODUCER_TILE_WORDS]
                    if start or end:
                        if not (0 < start <= end):
                            raise ValueError(f"Incomplete producer interval at {(b,h,q,n)}")
                        if polls >= 2:
                            if not start <= miss <= ready <= end:
                                raise ValueError(f"Invalid blocked RDMA interval at {(b,h,q,n)}")
                        elif polls not in (0, 1) or miss or ready:
                            raise ValueError(f"Unexpected RDMA wait state at {(b,h,q,n)}")
                        checks.append(dict(n_block=n, begin_ns=gt(start), end_ns=gt(end), poll_count=polls,
                                           rdma_wait_begin_ns=gt(miss) if miss else None,
                                           rdma_wait_end_ns=gt(ready) if ready else None))
                groups = []
                for j in range(GROUPS):
                    slot = work + PRODUCER_WORDS + j*GROUP_WORDS
                    sm, bx, by, bz, start, end = row[slot:slot+6]
                    if not start and not end:
                        continue
                    if not (0 < start <= end):
                        raise ValueError(f"Incomplete consumer interval at {(b,h,q,j)}")
                    tiles = []
                    for n in range(N_BLOCKS):
                        off = slot + 6 + 8*n
                        stamps = row[off:off+8]
                        if not any(stamps):
                            continue
                        q0, q1, v0, v1, k_wait_start, k_wait_end, v_wait_start, v_wait_end = stamps
                        if not (start <= q0 <= q1 <= v0 <= v1 <= end):
                            raise ValueError(f"Invalid consumer phase order at {(b,h,q,j,n)}: {stamps}")
                        tile = dict(n_block=n, qk_begin_ns=gt(q0), qk_end_ns=gt(q1),
                                    pv_begin_ns=gt(v0), pv_end_ns=gt(v1))
                        for role, a, z, issue in (("k", k_wait_start, k_wait_end, q0),
                                                  ("v", v_wait_start, v_wait_end, v0)):
                            if (a, z) == (1, 0):
                                begin_ns = end_ns = None
                            elif start <= a <= z <= issue:
                                begin_ns, end_ns = gt(a), gt(z)
                            else:
                                raise ValueError(f"Missing or invalid {role} readiness at {(b,h,q,j,n)}: {stamps}")
                            tile[f"{role}_wait_begin_ns"] = begin_ns
                            tile[f"{role}_wait_end_ns"] = end_ns
                        tiles.append(tile)
                    if {t['n_block'] for t in tiles if t['n_block'] < history_blocks} != set(range(history_blocks)):
                        raise ValueError(f"Missing historical consumer work at {(b,h,q,j)}")
                    groups.append(dict(warpgroup=j, sm=sm, block=[bx,by,bz],
                                       begin_ns=gt(start), end_ns=gt(end), tiles=tiles))
                if {g["warpgroup"] for g in groups} != {0, 1}:
                    raise ValueError(f"Missing or unexpected B1/4K consumer warpgroup at {(b,h,q)}")
                if {c["n_block"] for c in checks if c["n_block"] < history_blocks} != set(range(history_blocks)):
                    raise ValueError(f"Missing historical producer checks at {(b,h,q)}")
                if any((g['sm'], g['block']) != (producer['sm'], producer['block']) for g in groups):
                    raise ValueError(f"Warpgroup physical IDs differ at {(b,h,q)}")
                result.append(dict(user=b, head=h, query_block=q, producer=producer,
                                   producer_checks=checks, warpgroups=groups))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Private copy of dense source/attn")
    patch(parser.parse_args().directory)
