#!/bin/bash
# The report's measurements in one allocation on one GPU/NIC pair (node A: inference rank, GPU 0 / NIC 0; node B: store):
#   1. tools/final_grid.sh: plain-run grids of every implementation (results/p2final)
#   2. tools/tl_grid.sh: per-request timelines of recompute, the two final per-tile implementations and every option of
#      them (results/tlfinal; docs/sol.md §6-7)
#   3. tools/p4f_check.sh: slow-producer correctness of the final implementations and their options
#      (logs/p4f_check_final.log)
#   tools/final_campaign.sh JOB > logs/final_campaign.log 2>&1      (from the study folder; builds ext_v20 / attn_v6)
set -u
J=$1
D=/lustre/fsw/coreai_devtech_all/junyiq
T=$D/hstu-kv-rdma
POC=$(cd "$(dirname "$0")/.." && pwd)
T=${HPOC_CAMPAIGN_OUT:-$T/work/final_campaign-$J}
mkdir -p "$T/results" "$T/logs"
cd "$POC"
echo "== sources $(git rev-parse --short HEAD), $(git status --short csrc attn hstu_poc bench | wc -l) uncommitted source" \
  "files; nodes $(squeue -j $J -h -o %N); attn_v6 $(stat -c %y build/attn_v6/hpoc_attn.so | cut -c1-19)," \
  "ext_v20 $(stat -c %y build/ext_v20/hpoc_ext.so | cut -c1-19) $(date +%T)"
P2T_OUT="$T/results/p2final" bash "$POC/tools/final_grid.sh" "$J"
TL_OUT=$T/results/tlfinal bash $POC/tools/tl_grid.sh $J "recompute verbs.t4s.tile raw.pl.tile verbs.t4.tile \
verbs.g4s.tile verbs.t2.tile verbs.t3.tile verbs.t4sr.tile verbs.t.tile verbs.sp.tile verbs.rl.tile raw.t.tile raw.t2.tile"
bash $POC/tools/p4f_check.sh $J > $T/logs/p4f_check_final.log 2>&1
echo "p4f_check: $(grep -c -- '-> *PASS' $T/logs/p4f_check_final.log) PASS, $(grep -c FAIL $T/logs/p4f_check_final.log) FAIL"
echo "== build dirs after: attn_v6 $(stat -c %y build/attn_v6/hpoc_attn.so | cut -c1-19), ext_v20" \
  "$(stat -c %y build/ext_v20/hpoc_ext.so | cut -c1-19)"
echo "== final campaign done $(date +%T)"
