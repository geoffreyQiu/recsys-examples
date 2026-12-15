"""Write the comparison guide and numerical tables from the six case-level exports."""
import argparse
import csv
from pathlib import Path
from statistics import median


def load(p):
    with p.open() as f:
        return {(r["model"],int(r["H"])):r for r in csv.DictReader(f)}


def table(labels,rows):
    return "\n".join(["| "+" | ".join(labels)+" |","|"+"|".join(["---"]*len(labels))+"|",
                      *["| "+" | ".join(str(v) for v in r)+" |" for r in rows]])


def one(r,key):
    return f'{float(r[key]):,.1f}'


def main(p):
    release=load(p/"model/cases.csv")
    stock=load(p/"stock-request-groups.csv")
    control=load(p/"request/paired.csv")
    geometry=load(p/"model/geometry.csv")
    selected=load(p/"attention-lanes-selected.csv")
    with (p/"request/worker-requests.csv").open() as f:
        wr=list(csv.DictReader(f))
    trace=load(p/"attention/probe-calibration.csv")
    helper=load(p/"attention/helper-panel-breakdown.csv")
    tags=load(p/"attention/physical-owner-rdma-reads.csv")

    rows=[(m,h) for m in "SM" for h in (512,1024,2048)]
    key=lambda i:i[0]+" / "+f"{i[1]:,}"
    request=[]; operators=[]; ready=[]; breakdown=[]; overhead=[]; tile_supply=[]
    for i in rows:
        r,s,c,g,e,t=release[i],stock[i],control[i],geometry[i],selected[i],trace[i]
        pair=lambda phase:one(s,phase+"_measured_us")+" / "+one(s,phase+"_ideal_us")
        request.append([key(i),one(r,"measured_TFLOPs")+" / "+one(r,"sol_TFLOPs"),one(r,"measured_us"),one(r,"sol_us"),one(r,"gap_us"),one(s,"plain_stock_host_us"),
                        one(c,"physical_minus_ready_paired_median_host_us"),
                        one(r,"wire_us")+" / "+f'{median(float(z["post_to_final_pub_us"]) for z in wr if (z["model"],int(z["H"]))==i):,.1f}'])
        operators.append([key(i),pair("attention"),pair("projections"),pair("scatter"),pair("embedding_gather_head")])
        ready.append([key(i),one(g,"ready_roofline_us"),one(g,"longest_owner_tensor_floor_us"),one(g,"ready_kernel_replay_us"),
                      f'{float(g["geometry_floor_share_of_ready_gap_pct"]):.0f}%'])
        two=lambda a,b:f"{float(e[a])+float(e[b]):.1f}"
        breakdown.append([key(i),f'{e["layer"]} / {e["cta"]} / {e["sm"]} / {e["wg"]}',e["history_QK_tiles"]+" / "+e["candidate_QK_tiles"],
                          one(e,"KV_stage_wait_us"),two("QK_issue_us","QK_wait0_us"),one(e,"scale_mask_SiLU_cast_us"),
                          two("PV_issue_us","PV_wait0_us"),one(e,"WG_scheduler_us"),one(e,"private_expand_us"),
                          one(e,"unmarked_before_WG_done_us")])
        tg,hp=tags[i],helper[i]
        tile_supply.append([key(i),tg["multiple_poll_count"]+" / "+tg["owner_tag_reads"],one(tg,"median_tag_read_us"),
                            one(hp,"decode_median_us"),one(hp,"gate_median_us"),f'{float(hp["dsm_median_us"]):.2f}'])
        overhead.append([key(i),one(t,"stock_mean_us"),one(t,"envelope_only_mean_us"),
                         one(t,"median_layer_envelope_us"),one(t,"median_layer_sampled_us"),t["score_banks_verified"]])
    txt=["# FP8 fetch at batch 1 — the gap to the request roofline",
        "Model S and Model M use 1,024 candidates and history lengths of 512, 1,024 and 2,048. All comparisons use the released CPU-verbs per-tile fetch, one FP8 scale per token per head, and the selected fused attention kernel for that exact shape. S has three HSTU layers and M has eight. Times are in microseconds.",
        "## Request latency",
        "Moving the same physical KV reads and publications ahead of the timer saves 3.7–10.3 µs per request. The published gap is 223–236 µs for S and 718–779 µs for M. Most of the gap persists when all history KV is ready before the request starts. The slower local GPU schedule gives the NIC considerably more time to deliver each layer than the ideal model allows. Each speed pair uses the same whole-request useful Tensor Core FLOP numerator as the published roofline.",
        table(["Model / H","TFLOP/s measured / SoL","Published µs","SoL µs","Gap µs","Fresh plain µs","Saving with KV ready¹","Payload at peak / post to last publication"],request),
        "¹ Median paired difference over 48 interleaved live/ready pairs. The fresh plain column is a separate 48-replay run of the original benchmark. The untimed delivery control uses the same physical banks, wait instructions and graph. Its savings include posting and exposed delivery. Measured transfer service time can be much larger. [Paired replays](request/paired.csv) · [Pair order and dispersion](control-order-check.csv) · [Published timing cross-check](release-check.csv)",
        "At M/H2,048, posting through the final publication takes 697.8 µs for 34.08 MB, or 48.84 GB/s. Predelivering it saves 10.3 µs of request time. At S/H512, the same service rate falls to 30.54 GB/s for the smaller 1.62 MB transfer, yet predelivery still saves only 3.9 µs. Rates include software posting and publication. At M/H2,048, the first layer's final KV publication occurs about 27 µs after its attention starts. All later layers finish delivery before attention starts. Even a publication that falls inside the kernel can precede its consumer’s need for the tile. [Physical publication timeline](request/publication-attention.pdf) · [Per-layer clock alignment and uncertainty](request/worker-layers.csv)",
        "## Operator breakdown",
        "Each entry is **stock traced GPU active time / modeled critical-path time**, summed across the request. The live model includes any exposed wait in its fused-attention interval. Actual kernels appear in a single, median-nearest live replay per shape. Whole-request latency comes from plain runs. Adding the Nsight host lead-in to a plain timing would count profiler overhead.",
        table(["Model / H","Fused attention","Both projections","K/V scatter","Embedding + gather + head"],operators),
        "For **M/H1,024**, fused attention contributes 353.5 µs above the modeled live schedule across eight layers. The projections contribute another 277.0 µs and the two candidate scatters per layer contribute 54.4 µs. For **S/H1,024**, the respective excesses are 64.8, 75.8 and 15.1 µs across three layers. The projections handle 1,024 candidates regardless of history. The actual graph executes normalization, activation, gating and copying as separate operations, and the GEMMs achieve a fraction of chip peak. [Projection and native-kernel breakdown](model/nonattention.md) · [All operator groups and cross-run residual](stock-request-groups.csv) · [Full traced timeline](figures/request-breakdown.pdf)",
        "## Attention with the history already resident",
        "Four heads × eight 128-query-token output tiles give 32 math-owning CTAs. The remaining 88 CTAs in the fitted 120-CTA launch help decode or deliver K/V. Each output stays on its owning SM. The roofline prices scheduled attention math at all 132 SMs’ peak. Within the 32 owners, different query tiles visit different numbers of candidate tiles.",
        table(["Model / H","Ready-KV SoL / layer","Longest owner’s Tensor-only floor","Released ready kernel / layer","Share of ready gap forced by geometry²"],ready),
        "² The floor divides the busiest owner's scheduled QK and PV FLOPs by one SM’s peak at the roofline's reference clock (1.83 GHz). For M/H1,024 it visits 16 history and 16 candidate tiles. Fourteen candidate tiles are fully masked after QK has issued. At the device-reported 1.98 GHz clock ceiling, geometry still accounts for 26–41% across the six cases. Neither clock is a measured sustained frequency for these launches. [Owner-by-owner arithmetic and masking](model/METHOD.md) · [Geometry diagram](figures/attention-owner-bound.pdf)",
        "## Inside the fused kernel",
        "Read the timeline from the owner producer and decoder helpers to either math warpgroup. A helper checks readiness and ring-slot reuse, loads the packed bytes and scales, converts to BF16 and writes its shared-memory image. The sender issues an asynchronous DSM copy into the owner’s K or V stage. A consumer waits for K, issues QK, drains the WGMMA group, scales/masks/applies SiLU and casts the scores. It then waits for V, issues PV and drains that group. At M/H2,048 the newest 64-row tile uses private decoding in the owner. A DSM issue timestamp marks submission. A consumer K/V stage wait includes pipeline dependencies. [CUDA PTX instruction semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group)",
        "Helper service is visible even on a tile whose publication tag succeeds on its first load. The conversion range includes packed loads, scale reads, E4M3-to-half conversion, FP32 multiplications, BF16 packing and the synchronized store of the shared image. The helper gate also enforces ring-slot reuse. A K/V stage wait on the consumer can therefore occur after the remote bytes have arrived. The table reports per-check and per-plane medians in the instrumented trace. DSM is measured through issue only. [Producer reads](attention/physical-owner-rdma-reads.csv) · [Helper measurements](attention/helper-panel-breakdown.csv)",
        "Across the six traces, all 530 sampled owner readiness checks succeeded on their first poll. In contrast, the decoder helper took 3.39–3.70 µs per 32 KiB K or V plane (case medians), before that image could be consumed. Helpers work in parallel. Multiplying by the plane count would overstate exposed request time.",
        table(["Model / H","Repeated polls / sampled tag checks","Tag check","Load + convert + store","Helper gate","DSM issue"],tile_supply),
        "The following physical intervals are on **one late-finishing sampled math warpgroup** in one layer. QK and PV each include issue through the associated completion-wait ranges. The numbers count candidate and history tiles. All six selected warpgroups finish at the latest observed math-warpgroup timestamp of their launch. The last column covers time from the first CTA entry to that warpgroup’s completion outside the labeled ranges. The helper, producer and second math warpgroup can overlap this lane. [Full lane account](attention-lanes-selected.csv) · [All sampled layers and replays](attention-lanes-all.csv)",
        table(["Model / H","Layer / CTA / SM / WG","Hist / cand tiles","Wait K+V","QK","Mask + SiLU + cast","PV","WG sched.","Private expand","Unmarked"],breakdown),
        "At M/H1,024, the query owner with the largest scheduled arithmetic performs QK and PV on 16 history tiles and 16 candidate tiles. On the low-overhead single-phase probe, QK plus PV issue/completion averaged **20.8 µs**, scale/mask/SiLU/cast **16.9 µs** and K/V shared-stage waits **12.7 µs** per sampled math-warpgroup walk of that query tile. With equal tile counts, the pointwise range took 11.9 µs on the candidate tiles and 5.0 µs on the history tiles. Each duration applies to one 128-thread warpgroup and was measured in its own replay. The 35.8 µs Tensor-only floor applies to the entire owner CTA, whose two math warpgroups share one SM. The model counts dense scheduled rectangles, but its peak stage service does not charge this measured sequence of issue, barriers, masking and conversion.",
        "[Consumer phase figure](figures/consumer-time.pdf) · [Phase means for the query tile with the most scheduled work](attention/longest-work-owner-breakdown.csv) · [Native QK/PV tile-ID checks](attention/verified-qk-pv-tile-issues.csv.gz)",
        "## Reading the six timelines",
        "[All six native timelines (PDF)](attention/attention-timelines.pdf). Each page shows physical SM occupancy by CTA, the producer/helper/consumer lanes and a tile-level zoom. Each time axis starts at the first recorded CTA in that launch. Cluster 0, 7 or 14 receives detailed markers in each sampled replay. Every replay records the 120 CTA envelopes. Probed ranges are wall-clock intervals between timestamp instructions. They include scheduling, instrumentation and any completion wait. They cannot determine single-instruction latency or independent savings from removing a stage.",
        table(["Model / H","Stock request mean","Envelope-build request mean","Per-layer envelope probe","Per-layer detailed probe","Verified banks"],overhead),
        "The detailed probes lengthened the median attention span by about 20–40% against the original native GPU kernels. Use the original-binary Nsight ranges and uninstrumented ready controls for absolute kernel time. Use the instrumented lanes to locate dependencies and distinguish publication polling from later shared-stage waits. The request, full kernel trace and sparse observer use three separate Eos allocations, one IB-connected pair at a time. [Native trace definitions](attention/METHOD.md) · [Raw capture index](raw-archive.csv) · [Reproduction](REPRODUCE.md)"]
    sparse=p/"attention/sparse-phase-comparison.csv"
    if sparse.exists():
        with sparse.open() as f:
            tests={(r["model"],int(r["H"]),int(r["mode"])):r for r in csv.DictReader(f)}
        calibration=load(p/"attention/sparse-probe-calibration.csv")
        sparse_rows=[]
        for i in rows:
            arms=[tests[(*i,mode)] for mode in (1,2,3)]
            cal=calibration[i]
            sparse_rows.append([key(i),one(cal,"untouched_kernel_nsight_us"),one(cal,"sparse_median_envelope_us"),
                               *[one(arm,"sparse_total_us")+" / "+one(arm,"detail_total_us") for arm in arms]])
        txt+=["## Observer sensitivity","A separate physical run probes one phase at a time in the two math warpgroups of one output CTA, keeping two totals in registers until the full tile walk finishes. Each mode covers all eight input banks and the same candidate/history walk. The three measurements come from separate replays. The empty-timer control and per-mode request latency are available in the data. The sparse and detailed ranges below are gross source-level timings. The sparse kernel spans lie within −7.6% to +2.2% of the native Nsight durations. These envelopes start inside the kernel and were captured in a different job. Across all three histories, the scale/mask/SiLU/cast range is the largest of the three sampled consumer phases on S. QK and PV issue and completion together are the largest of the three on M. Detailed probes overstate the S K/V stage waits by 2.2–3.3×. Use the sparse values for phase magnitudes and the detailed timelines for ordering and overlap.",
              table(["Model / H","Stock kernel","Sparse kernel","K/V wait, sparse / detailed","Mask + SiLU + cast, sparse / detailed","QK + PV, sparse / detailed"],sparse_rows),
              "[Observer-sensitivity figure](attention/phase-probe-sensitivity.pdf) · [Phases, timer control and candidate/history split](attention/sparse-phase-comparison.csv) · [Native/sparse calibration](attention/sparse-probe-calibration.csv)"]
    (p/"README.md").write_text("\n\n".join(txt)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("results",type=Path)
    main(a.parse_args().results)
