#!/bin/bash
# The raw GDAKI single-stream levels in one allocation on one GPU/NIC pair (node A: inference rank, GPU 0 / NIC 0;
# node B: KV storage), builds ext_v26 / attn_v9 (post_plan kernel, attention wait mode 6):
#   1. plain-run small grid (72 points): raw.sfg.tile (single stream, the final level), raw.pl.tile (post graph on its own
#      stream), verbs.t4s.tile (CPU verbs per-tile), the single-stream options raw.sf.tile (table index in pinned host
#      memory), raw.sk.tile (post kernel launched before the graph) and raw.ss.tile (PDL bridge, the publisher kept), and
#      recompute + local hit (GPU 0)
#   2. plain-run full grid (142 points): raw.sfg.tile, raw.pl.tile, verbs.t4s.tile
#   3. timelines (24 cells): recompute + local hit, raw.sfg.tile, raw.pl.tile, verbs.t4s.tile, raw.sf.tile
# Results: results/p2ss (grids), results/tlss (timelines). Correctness: logs/p4f_check_final_ss.log (same builds).
#   tools/ss_campaign.sh JOB > logs/ss_campaign.log 2>&1      (from the study folder)
set -u
J=$1
T=/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma
POC=$(cd "$(dirname "$0")/.." && pwd)
T=${HPOC_CAMPAIGN_OUT:-$T/work/ss_campaign-$J}
mkdir -p "$T/results" "$T/logs"
export HPOC_BUILD_DIR=$POC/build/ext_v26 HPOC_ATTN_BUILD_DIR=$POC/build/attn_v9 P2T_RECOMPUTE_GPU=0
cd "$POC"
echo "== sources $(git rev-parse --short HEAD), $(git status --short csrc attn hstu_poc bench | wc -l) uncommitted source" \
  "files; nodes $(squeue -j $J -h -o %N); attn_v9 $(stat -c %y build/attn_v9/hpoc_attn.so | cut -c1-19)," \
  "ext_v26 $(stat -c %y build/ext_v26/hpoc_ext.so | cut -c1-19) $(date +%T)"
P2T_OUT=$T/results/p2ss bash tools/p2t_grid.sh $J small \
  "raw.sfg.tile raw.pl.tile verbs.t4s.tile raw.sf.tile raw.sk.tile raw.ss.tile recompute"
P2T_OUT=$T/results/p2ss bash tools/p2t_grid.sh $J full "raw.sfg.tile raw.pl.tile verbs.t4s.tile"
TL_OUT=$T/results/tlss bash tools/tl_grid.sh $J "recompute raw.sfg.tile raw.pl.tile verbs.t4s.tile raw.sf.tile"
echo "== build dirs after: attn_v9 $(stat -c %y build/attn_v9/hpoc_attn.so | cut -c1-19), ext_v26" \
  "$(stat -c %y build/ext_v26/hpoc_ext.so | cut -c1-19)"
echo "== ss campaign done $(date +%T)"
