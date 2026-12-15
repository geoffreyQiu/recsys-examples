#!/usr/bin/env bash
# Reproduce the original coarse transport, break-even and paired cause figures.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:?Pass an output directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
work=$(mktemp -d "$out/.views-XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
script=tools/c256
data=results/bf16/c256
modes=verbs.b.5a,verbs.t.fused,verbs.t4s.tile,raw.t.fused,raw.pl.tile,gdaki.t.fused,gdaki.t.tile,proxy.t.fused
python3 "$script/p2f_prep.py" "$data/transport" "$work/views"
python3 "$script/p2t_to_p2c.py" "$work/views/compare" "$work/flat"
python3 "$script/report_figs.py" "$work/flat" --cost "$out/cost-per-user.png"
python3 "$script/p2c_breakeven.py" "$work/flat" --configs S,M,L -o "$out/breakeven.png"
python3 "$script/p2t_report.py" "$work/views/all" --compare "$modes" \
    --best "$out/best-impl.png" --ablation "$out/opt-ablation.png" --bound "$out/rdma-vs-bound.png"
python3 "$script/plot_plain_sol_causes.py" "$data/paired" --out "$out"
