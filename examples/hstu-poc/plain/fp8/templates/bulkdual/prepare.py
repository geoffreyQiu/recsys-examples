"""Apply the narrow mixed-KV producer adaptation to the baseline BF16 source."""
from pathlib import Path
import os
import shutil

HERE = Path(__file__).resolve().parent
DEFAULT = os.environ.get('HPOC_FP8_BASE')

def prepare(out, threads=128):
    src = Path(os.environ.get('HPOC_FP8_BASE', DEFAULT)) / 'attn'
    dest = Path(out) / 'attn'
    shutil.copytree(src, dest, dirs_exist_ok=True)
    root = dest / 'hstu_hopper'
    def edit(name, old, new, count=1):
        p = root / name
        s = p.read_text()
        if s.count(old) < count:
            raise RuntimeError(f'{p}: missing expected baseline text {old!r}')
        p.write_text(s.replace(old, new, count))
    h = (HERE / 'fp8_sm90.cuh').read_text()
    a, b = h.index('struct History {'), h.index('__device__')
    (root / 'fp8_wire.h').write_text('#pragma once\n#include <cstdint>\nnamespace hpoc_wire {\n'+h[a:b]+'}\n')
    (root / 'fp8_sm90.cuh').write_text(h[:a] + h[b:])
    edit('hstu.h', '#pragma once', '#pragma once\n#include "fp8_wire.h"')
    edit('hstu.h', '  int kv_wait_mode = 0;', '  hpoc_wire::History wire{};\n  int kv_wait_mode = 0;')
    cpp = 'hstu_ops_gpu.cpp'
    edit(cpp, 'static struct {\n  int64_t ready', 'static thread_local struct {\n  int64_t ready')
    edit(cpp, 'void hpoc_set_kv_wait(', '''static thread_local hpoc_wire::History wire{};
void set_wire(int64_t k, int64_t v, int64_t blocks, int64_t bytes, int64_t heads, int64_t group_shift) {
  wire = {reinterpret_cast<uint8_t const*>(k), reinterpret_cast<uint8_t const*>(v),
          nullptr, nullptr, int(blocks), int(bytes), int(heads), int(group_shift)};
}
void hpoc_set_kv_wait(''')
    edit(cpp, '  params.kv_ready =', '''  params.wire = wire;
  params.wire.carrier_k = params.k_ptr;
  params.wire.carrier_v = params.v_ptr;
  params.kv_ready =''')
    namespace = f'hpoc_wire{threads}_gap_bulkdual'
    edit(cpp, 'hpoc_attn,', namespace+',', 2)
    edit(cpp, '  m.def("set_kv_wait', '''  m.def("set_wire(int k, int v, int blocks, int bytes, int heads, int group_shift) -> ()", &fbgemm_gpu::hstu::set_wire);
  m.def("set_kv_wait''')
    # Only instantiate the causal target forward used by the campaign.
    p = root / cpp
    s = p.read_text()
    a = s.index('  RAB_SWITCH', s.index('void run_hstu_fwd_mask'))
    b = s.index('\n}', a)
    s = s[:a]+'''  TORCH_CHECK(params.is_causal && params.is_target && !params.has_rab, "causal target KV only");
  run_hstu_fwd_<90, Dtype, Headdim, false, false, true, false, true, false, 0>(params, stream);'''+s[b:]
    p.write_text(s)
    launch = 'hstu_fwd_launch_template.h'
    edit(launch, 'params.kv_wait_mode, params.kv_trace', 'params.kv_wait_mode, params.kv_trace, params.wire')
    edit(launch, 'Kernel_traits::NumProducerThreads>', 'HPOC_DECODE_THREADS>')
    kernel = 'hstu_fwd_kernel.h'
    edit(kernel, 'if (warp_idx_in_warpgroup == 0) {\n      PipelineState smem_pipe_write_k',
         'if (threadIdx.x < HPOC_DECODE_THREADS) {\n      PipelineState smem_pipe_write_k')
    edit('kernel_traits.h', '    int sn_valid_block_max;\n  };\n};', '    int sn_valid_block_max;\n  };\n  alignas(128) uint8_t smem_fp8_scratch[2*(16384 + 128*4) + 2*sizeof(uint64_t)];\n};')
    edit(launch, '  int smem_size = sizeof', '  static_assert(sizeof(typename Kernel_traits::SharedStorage) + 1024 <= 227 * 1024, "FP8 producer shared storage exceeds H100 per-block limit");\n  int smem_size = sizeof')
    sched = 'tile_scheduler.hpp'
    edit(sched, '      return {new_tile_idx};', '''      if constexpr (NumProducerThreads > 32) {
        cutlass::arch::NamedBarrier::sync(NumProducerThreads, 7); // ProducerWG
        new_tile_idx = *tile_count_smem;
      }
      return {new_tile_idx};''')
    main = 'mainloop_fwd_sm90_tma_gmma_ws.hpp'
    edit(main, 'namespace flash {', '#include "fp8_wire.h"\n#include "fp8_sm90.cuh"\n\nnamespace flash {')
    edit(main, '    unsigned long long* kv_trace;', '    unsigned long long* kv_trace;\n    hpoc_wire::History wire;', 2)
    edit(main, '        args.kv_trace};', '        args.kv_trace, args.wire};')
    edit(main, '      if (kv_tile_mode == 5) {', '''      if (kv_tile_mode == 6) {
        const int start = nb * static_cast<int>(get<1>(TileShape_MNK{}));
        if (start < kv_hist_len) {
          const int need = (mainloop_params.wire.blocks * 64 - start + kv_tile_rows - 1) / kv_tile_rows;
          const auto* deadlines = reinterpret_cast<const unsigned long long*>(mainloop_params.kv_ready);
          const auto* origin = reinterpret_cast<const unsigned long long*>(mainloop_params.kv_seq);
          unsigned long long due = *origin + deadlines[need - 1];
          while (hpoc_gtimer() < due) {}
        }
      }
      if (kv_tile_mode == 5) {''')
    # Packed transport publishes padded records from the tail, including short final rows.
    edit(main, '(kv_hist_len - (full_history_gate ?', '(mainloop_params.wire.blocks * 64 - (full_history_gate ?', 3)
    p = root / main
    s = p.read_text()
    a = s.index('    int lane_predicate = cute::elect_one_sync();', s.index('auto tile_wait ='))
    b = s.index('\n  }\n', a)
    p.write_text(s[:a]+(HERE/'load_tiles.inc').read_text()+s[b:])
    return dest
