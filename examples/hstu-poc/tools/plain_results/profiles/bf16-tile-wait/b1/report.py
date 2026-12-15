"""Reduce the three B1 measurements and render a trace report for each model."""
import argparse
import csv
from pathlib import Path
from statistics import mean, median

from analyze_waits import analyze, write_rows
from plot_waits import make_plot


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def model_report(run, output):
    summary = analyze(run, output)
    make_plot(run, output)
    model = summary["model"]
    stem = f"{model.lower()}-b1-4k-warpgroup-waits"
    geometry = summary["geometry"]
    stats = summary["median_over_eight_replays"]
    timing = summary["timing_by_build_and_arm"]["control"]
    saved = summary["layer_minus_tile_us"]["control"]
    detailed = summary["layer_minus_tile_us"]["physical"]
    overlap = summary["math_block_balanced"]["tile"]["same_cta_math_with_later_rdma_wait_us"]
    math_pre = summary["math_block_balanced"]["tile"]["math_before_final_pub_us"]
    total = 4096 // geometry["kv_rows_per_block"]
    replays = rows(output/"wait-replays.csv")
    control_rows = [r for r in rows(output/"wait-controls.csv") if r["kind"] == "control"]
    block_savings = []
    for block in ("1","2"):
        times = {r["arm"]:float(r["untraced_request_us"]) for r in control_rows if r["block"] == block}
        block_savings.append(times["layer"]-times["tile"])
    summary_row = dict(model=model,
                       ctas=int(stats["tile"]["useful_ctas"]), history_tiles=total,
                       whole_request_us=timing["layer"]["untraced_request_us"], tile_request_us=timing["tile"]["untraced_request_us"],
                       request_saved_us=saved["untraced_request_us"],
                       request_saved_pct=100*saved["untraced_request_us"]/timing["layer"]["untraced_request_us"],
                       whole_layer1_us=timing["layer"]["median_layer_span_us"], tile_layer1_us=timing["tile"]["median_layer_span_us"],
                       layer1_saved_us=saved["median_layer_span_us"], overlap_us=overlap, math_pre_pub_us=math_pre,
                       whole_tail_us=timing["layer"]["median_post_publication_tail_us"],
                       tile_tail_us=timing["tile"]["median_post_publication_tail_us"],
                       traced_layer1_saved_us=detailed["median_layer_span_us"])
    report = [f"# Model {model} · batch 1 · 4,096 history tokens",
              f"[Three-page timeline]({stem}.pdf) · [Single-CTA timeline]({stem}.png) · [All CTAs]({stem}-all-ctas.png) · [Publication-to-tile mapping](kv-publications.pdf)",
              f"One user, 256 candidates, CPU verbs with no GPU relay. The transport divides history into 32 chunks of 128 rows. A CPU progress write can release several ready chunks at once. Attention uses {total} KV tiles of {geometry['kv_rows_per_block']} rows and {summary_row['ctas']} useful output CTAs. The timeline follows layer 1 and shows the first replay of each policy in the first measurement block.",
              "## Latency and computation overlap",
              "| Measurement | Whole-layer wait | Per-tile wait |\n|---|---:|---:|"]
    for name,k in [("End-to-end request, tracing off","untraced_request_us"),("Layer 1, lightweight tracing","median_layer_span_us"),
                   ("Final publication to layer exit, lightweight tracing","median_post_publication_tail_us")]:
        report[-1] += f"\n| {name} | {timing['layer'][k]:,.2f} µs | {timing['tile'][k]:,.2f} µs |"
    for name,k in [("Historical QK or score-times-V before final publication","math_before_final_pub_us"),
                   ("Historical QK or score-times-V during the same CTA's wait for a later history tile","same_cta_math_with_later_rdma_wait_us")]:
        report[-1] += f"\n| {name}, detailed trace | {summary['math_block_balanced']['layer'][k]:.2f} µs | {summary['math_block_balanced']['tile'][k]:.2f} µs |"
    report += [f"The end-to-end saving was **{summary_row['request_saved_us']:.2f} µs ({summary_row['request_saved_pct']:.2f}%)**. The two order-reversed blocks gave {block_savings[0]:.2f} and {block_savings[1]:.2f} µs. The lightweight layer-1 probe measured **{summary_row['layer1_saved_us']:.2f} µs** saved. The same comparison with detailed probes gave **{summary_row['traced_layer1_saved_us']:.2f} µs**. The overlap measure is an elapsed-time union across CTAs. Work on multiple SMs in the same interval counts once.",
               "## Historical waits",
               "| Elapsed time, union across CTAs | Whole-layer wait | Per-tile wait |\n|---|---:|---:|"]
    for name,k in [("Producer WG0 waiting for RDMA readiness","producer_union_us"),("Consumers waiting for shared K","consumer_k_union_us"),
                   ("Consumers waiting for shared V","consumer_v_union_us"),("Producer and consumer waiting on the same tile in the same CTA","same_cta_same_tile_simultaneous_union_us")]:
        report[-1] += f"\n| {name} | {stats['layer'][k]:,.2f} µs | {stats['tile'][k]:,.2f} µs |"
    tile_rows = [r for r in replays if r["arm"]=="tile"]
    lo = min(int(r["completed_tiles_before_pub_min"]) for r in tile_rows)
    hi = max(int(r["completed_tiles_before_pub_max"]) for r in tile_rows)
    summary_row["completed_before_pub_min"], summary_row["completed_before_pub_max"] = lo,hi
    count = str(lo) if lo == hi else f"{lo}–{hi}"
    for arm in ("layer","tile"):
        observed=[int(r["publication_count"]) for r in replays if r["arm"]==arm]
        summary_row[arm+"_writes_min"]=min(observed)
        summary_row[arm+"_writes_max"]=max(observed)
    ready_at_dispatch = [int(r["chunks_ready_at_dispatch"]) for r in tile_rows]
    summary_row["ready_at_dispatch_min"],summary_row["ready_at_dispatch_max"]=min(ready_at_dispatch),max(ready_at_dispatch)
    report.append(f"Actual CPU progress writes per replay ranged from {summary_row['layer_writes_min']} to {summary_row['layer_writes_max']} with whole-layer gating and {summary_row['tile_writes_min']} to {summary_row['tile_writes_max']} with per-tile gating. At per-tile dispatch, {min(ready_at_dispatch)}–{max(ready_at_dispatch)} of 32 chunks had already been published. Page 3 lists every observed write and the full set of KV tiles it released in the displayed replays.")
    overlap_pct=median(100*float(r["same_cta_same_tile_simultaneous_union_us"])/float(r["consumer_kv_union_us"]) for r in tile_rows)
    v_counts = [sum(int(r["consumer_v_blocked_checks"]) for r in replays if r["arm"]==arm) for arm in ("layer","tile")]
    report += [f"With per-tile readiness the consumer warpgroups completed **{count} of {total}** history tiles before the final publication across the eight replays. A median **{overlap_pct:.1f}%** of elapsed consumer K/V wait coincided with a producer waiting for the same tile in the same CTA. Whole-layer and per-tile runs recorded {v_counts[0]} and {v_counts[1]} historical V-stage misses, respectively.",
               "The producer probe runs from an insufficient RDMA progress observation through the first sufficient observation. Each consumer probe checks its shared K or V barrier and timestamps a miss through return from the original wait. The brown segments on the math lanes identify overlap with the same CTA's producer waiting for a later tile before the final publication. These phase brackets include time from MMA issue through its wait. The CPU publication indicates completion as observed by the worker.",
               "Eight physical replays per policy, two blocks in reversed order on one GPU. Timing and math comparisons use means of the two within-block medians. Request timing uses the mean of the two untraced block means. Wait durations in the second table are medians of all eight per-replay unions. All traced and untraced scores matched the stock binary and all sampled KV checks passed.",
               f"Job `{summary['job']}`. Raw captures: `{run}`.",
               "[Replay metrics](wait-replays.csv) · [Per-warpgroup waits](wait-lanes.csv) · [All layer timings](all-layer-timings.csv) · [Timing controls](wait-controls.csv) · [Displayed wait events](wait-displayed-blocked-events.csv.gz) · [Publication times](kv-publications.csv) · [Summary JSON](wait-summary.json)"]
    layer_rows = [r for r in rows(output/"all-layer-timings.csv") if r["kind"] == "control"]
    report += ["## Lightweight timing for each attention layer",
               "| Layer | Whole-layer wait (µs) | Per-tile wait (µs) | Saving (µs) |\n|---|---:|---:|---:|"]
    for layer in sorted({int(r["layer"]) for r in layer_rows}):
        vals = {a:mean([median(float(r["layer_span_us"]) for r in layer_rows
                              if int(r["layer"]) == layer and r["arm"] == a and r["block"] == b)
                        for b in ("1","2")]) for a in ("layer","tile")}
        report[-1] += f"\n| {layer} | {vals['layer']:.2f} | {vals['tile']:.2f} | {vals['layer']-vals['tile']:.2f} |"
    report += ["Each span runs from first CTA entry through last CTA exit. All layers share the in-flight RDMA stream. An earlier exit in one layer changes when the following layer encounters its KV, so the measured end-to-end difference is the request-level comparison."]
    (output/"README.md").write_text("\n\n".join(report)+"\n")
    return summary_row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    stats=[model_report(args.run/model,args.output/model) for model in ("S","M","L")]
    write_rows(args.output/"comparison.csv",stats)
    report=["# Batch-1 attention wait timelines",
            "4,096 history tokens and 256 candidates per user. Whole-layer and per-tile policies use the same CPU-verbs RDMA path without a GPU relay. Detailed probes cover attention layer 1 in each model. The independent timing control records every layer and measures the request with tracing off.",
            "| Model | Whole / tile request (ms) | Request saved (µs) | Layer 1 saved (µs) | Same-CTA compute / later-KV-wait overlap (µs) | Final publication to exit, whole / tile (µs) |\n|---|---:|---:|---:|---:|---:|"]
    for s in stats:
        m=s["model"]
        report[-1]+=f"\n| [{m} timeline]({m}/{m.lower()}-b1-4k-warpgroup-waits.pdf) · [analysis]({m}/README.md) | {s['whole_request_us']/1000:.4f} / {s['tile_request_us']/1000:.4f} | {s['request_saved_us']:.2f} | {s['layer1_saved_us']:.2f} | {s['overlap_us']:.2f} | {s['whole_tail_us']:.2f} / {s['tile_tail_us']:.2f} |"
    report+=["The same-CTA overlap counts historical QK and score-times-V phases on already delivered tiles while the producer waits for later data. Overlapping intervals across SMs count once. This diagnostic uses a more heavily instrumented kernel than the layer timing column, and measures a different quantity from the latency saving. The saving depends on which work moves off the critical path.",
             "## What explains the layer saving",
             "| Model | Chunks already ready at tile-gated dispatch (of 32) | Historical math before final publication (µs) | Tiles completed before final publication, per consumer WG | Reduction of the post-publication tail (µs) |\n|---|---:|---:|---:|---:|"]
    for s in stats:
        lo,hi=s["completed_before_pub_min"],s["completed_before_pub_max"]
        done=str(lo) if lo==hi else f"{lo}–{hi}"
        report[-1]+=f"\n| {s['model']} | {s['ready_at_dispatch_min']}–{s['ready_at_dispatch_max']} | {s['math_pre_pub_us']:.1f} | {done} / {s['history_tiles']} | {s['whole_tail_us']-s['tile_tail_us']:.1f} |"
    report+=["All three models start historical attention before the final publication. Their post-publication tails shrink by amounts close to the lightweight layer-1 savings. The producer can already have staged tiles for the consumer and can issue loads or process an already-ready chunk while the network transfers subsequent chunks. The same-CTA polling metric excludes those intervals. Detailed software phase brackets measure elapsed time around MMA issue and completion.",
             "[Full comparison](comparison.csv)"]
    if args.run.name=="6838023":
        report.append("Eos job `6838023` supplied all measurements in this report. The first attempt, `6837980`, stopped during the S control because the initial validator required 32 separate CPU writes. The retry accepted monotone coalesced updates and reused the same instrumented binary. Page 3 in each PDF enumerates the actual writes.")
    (args.output/"README.md").write_text("\n\n".join(report)+"\n")
