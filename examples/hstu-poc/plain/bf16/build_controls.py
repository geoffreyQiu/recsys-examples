"""Build the ideal-link deadline and publication controls in the plain-run cache."""
import os
import shutil
import subprocess
from pathlib import Path
from hstu_poc import attn_ext
CACHE = Path(os.environ['HPOC_PLAIN_CACHE'])
BASE = Path(__file__).resolve().parents[2]

def build():
    dest=CACHE/'ideal_build'
    dest.mkdir(exist_ok=True)
    source=dest/'attn'
    if not source.exists():
        shutil.copytree(BASE/'attn', source)
    file='hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp'
    original=(BASE/'attn'/file).read_text()
    marker='    auto tile_wait = [&](int nb) {'
    wait='''
      // Counterfactual only. Data already reside in HBM. Release each reverse-history step
      // at its ideal physical payload time measured from the graph's first timestamp.
      if (kv_tile_mode == 8) {
        const int start = nb * static_cast<int>(get<1>(TileShape_MNK{}));
        if (start < kv_hist_len) {
          const int need = (kv_hist_len - start + kv_tile_rows - 1) / kv_tile_rows;
          if (kv_got < need) {
            const auto* due = reinterpret_cast<const unsigned long long*>(mainloop_params.kv_ready);
            const auto begin = *reinterpret_cast<const unsigned long long*>(mainloop_params.kv_seq);
            const int steps = (kv_hist_len + kv_tile_rows - 1) / kv_tile_rows;
            if (hpoc_gtimer() >= begin + due[steps-1]) {
              kv_got = steps;
            } else {
              while (hpoc_gtimer() < begin + due[need-1]) {}
              kv_got = need;
            }
          }
        }
      }'''
    assert original.count(marker)==1
    target=source/file
    new=original.replace(marker, marker+wait)
    if target.read_text()!=new: target.write_text(new)
    attn_ext.ATTN=str(source)
    attn_ext.BUILD=str(dest/'build')
    attn_ext.attn_ext(True)

if __name__ == '__main__':
    build()
    subprocess.run(['nvcc', '-O3', '-std=c++17', '-arch=sm_90', '-shared', '-Xcompiler', '-fPIC',
                    str(Path(__file__).with_name('publisher.cu')), '-o', str(CACHE/'ideal_build'/'publisher.so')], check=True)
