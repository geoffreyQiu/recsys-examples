#!/bin/bash
# From any directory: bash work/final_md/analyze.sh <fresh-output-directory>
set -euo pipefail
O=$(realpath -m "${1:?Supply an output directory}")
V="$O/views"
cd "$(dirname "$0")/../.."
mkdir -p "$O"
bash tools/make_figs.sh "$O/figures" "$V" > "$O/make_figs.log" 2>&1
CMP=verbs.b.5a,verbs.t.fused,verbs.t4s.tile,raw.t.fused,raw.pl.tile,gdaki.t.fused,gdaki.t.tile,proxy.t.fused
python3 tools/p2t_report.py "$V/p2final/all" --compare $CMP --best "$O/best.png" --ablation "$O/abl.png" \
    --bound "$O/bound.png" --md > "$O/p2t_report.md" 2>&1
python3 tools/p2c_breakeven.py "$V/p2final_flat" -o "$O/be.png" --configs S,M,L --md > "$O/breakeven.md" 2>&1
python3 tools/report_figs.py "$V/p2final_flat" --cost "$O/cost.png" --configs S,M,L > "$O/report_figs.txt" 2>&1
python3 tools/sol.py grid "$V/p2final/compare" > "$O/sol_grid_p2final.md" 2>&1
python3 tools/sol.py grid results/tlfinal > "$O/sol_grid_tlfinal.md" 2>&1
python3 tools/sol.py vs results/tlfinal verbs.t4s.tile,raw.pl.tile > "$O/sol_vs_measured.md" 2>&1
python3 tools/tl_report.py results/tlfinal --json "$O/tlfinal.json" > "$O/tl_report.md" 2>&1
# per-tile options against the final implementations (first:second, negative = first faster), the relay family among
# itself, raw GDAKI's options, and the two final implementations against each other
python3 tools/tl_compare.py results/tlfinal verbs.t4s.tile:verbs.g4s.tile verbs.t4s.tile:verbs.t2.tile \
    verbs.t4s.tile:verbs.sp.tile verbs.t4s.tile:verbs.t.tile verbs.t4s.tile:verbs.rl.tile \
    verbs.t4s.tile:verbs.t4.tile verbs.t4s.tile:verbs.t4sr.tile verbs.t3.tile:verbs.t4s.tile verbs.t2.tile:verbs.t.tile verbs.sp.tile:verbs.t.tile \
    verbs.rl.tile:verbs.t.tile raw.t2.tile:raw.t.tile raw.pl.tile:raw.t2.tile raw.pl.tile:raw.t.tile \
    raw.pl.tile:verbs.t4s.tile > "$O/tl_compare_all.md" 2>&1
python3 tools/sol.py serving > "$O/sol_serving.md" 2>&1
python3 tools/p5x_report.py results/p5s results/p5x -o "$O/slo.png" --md > "$O/p5x_report.md" 2>&1
python3 tools/p5s_report.py results/p5s -o "$O/cap.png" --md > "$O/p5s_report.md" 2>&1
echo analyze done
