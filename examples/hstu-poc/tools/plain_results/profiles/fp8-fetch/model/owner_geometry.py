"""Compute ready-KV tensor throughput bounds of the native one-CTA-per-output schedule."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median

from ideal_schedule import ROOT, roof, write


def input_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def owner_tiles(h, c, bm, bn, dim):
    owners = []
    # Native get_block_info and Is_target in hstu_fwd_kernel.h, B1, one head, aligned H and C.
    # Every head schedules the same eight 128-query-token owners independently.
    assert h % bn == 0 and c % bm == 0 and bm % bn == 0
    for q in range(0, c, bm):
        upper = math.ceil(min(h+c, h+q+bm)/bn)
        mask = upper - (h+q)//bn
        # Walk the actual non-IntraWGOverlap (both selected head dimensions) consumer loop.
        # Advance from n_block_max - 1. The history jump executes AFTER the current QK and PV tile.
        visited = []
        nb = upper - 1
        while nb >= 0:
            visited.append(nb)
            if q > h and len(visited) == mask:
                nb = min(nb, h//bn)
            nb -= 1
        candidate = sum(nb*bn >= h for nb in visited)
        history = len(visited) - candidate
        assert history == h//bn and candidate == (bm//bn if q > h else (q+bm)//bn)
        candidate_ids = [nb for nb in visited if nb*bn >= h]
        diagonal_ids = set(range((h+q)//bn, (h+q+bm)//bn))
        assert diagonal_ids <= set(candidate_ids)
        scheduled = 4 * bm * bn * dim * (candidate+history)
        useful = 4 * bm * dim * (h+1)
        owners.append(dict(q_start=q, q_end_exclusive=q+bm, history_tiles=history, candidate_tiles=candidate,
                           diagonal_candidate_tiles=len(diagonal_ids), fully_masked_candidate_tiles=candidate-len(diagonal_ids),
                           first_candidate_tile_id=candidate_ids[0], last_candidate_tile_id=candidate_ids[-1],
                           scheduled_tensor_flops=scheduled, useful_tensor_flops=useful,
                           tile_tensor_flops=4*bm*bn*dim))
    return owners


def measurements(case, directory):
    results = []
    for src in ("register-kernels.csv", "boundary-kernel-screen.csv", "boundary-kernel-refinement.csv"):
        for r in input_rows(directory/src):
            same_key = all(r[k] == case[k] for k in ("model","B","H","binary_sha256"))
            route_matches = (r.get("route") or r.get("policy")) == case["producer"]
            if not same_key or not route_matches:
                continue
            if r.get("wait","4") != "4" or r.get("measured", "True") != "True":
                continue
            results.append(dict(model=case["model"], B=case["B"], H=case["H"], C=case["C"],
                                route=case["producer"], binary_sha256=r["binary_sha256"], source=src,
                                phase=r.get("phase","boundary"), job=r["job"], blocks=r["blocks"],
                                wait_mode=4, ready_kernel_replay_us=float(r.get("us") or r["kernel_us"])))
    if not results:
        raise ValueError(f"No selected tagged-kernel receipt for {case['model']} H{case['H']}")
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"outputs/fp8-b1-gap-c1024/model")
    parser.add_argument("--released",type=Path,default=ROOT/"outputs/fp8-followup-c1024")
    args=parser.parse_args()
    cases=input_rows(args.out/"cases.csv")
    hw_path=args.out.parent/"request/hardware.csv"
    device_clocks={r["model"]:int(r["device_property_clock_rate_hz"]) for r in input_rows(hw_path)} if hw_path.exists() else {}
    summaries, owner_rows, benches = [], [], []
    for c in cases:
        model, h, route = c["model"], int(c["H"]), c["producer"]
        layers, _, heads, dim=roof.sol.CFG[model]
        bm, bn, _, _=roof.sol.geometry(model)
        owners = owner_tiles(h, int(c["C"]), bm, bn, dim)
        owner_count = len(owners)*heads
        assert owner_count == int(c["owners"]) == 32
        scheduled = sum(o["scheduled_tensor_flops"] for o in owners)*heads
        useful = sum(o["useful_tensor_flops"] for o in owners)*heads
        attn = [op for op in roof.sol.ops_fetch(model,1,h,1024) if op["layer"] == 0 and op["part"] in ("ac","ah")]
        assert sum(op["scheduled_tensor_flops"] for op in attn) == scheduled
        assert sum(op["flops"] for op in attn) == useful
        frequency = roof.sol.HW["tensor"]/132/4096       # fixed reference clock implicit in the published SoL
        sm_peak = roof.sol.HW["tensor"]/132
        heavy = max(o["scheduled_tensor_flops"] for o in owners)
        receipts = measurements(c, args.released)
        benches.extend(receipts)
        times = [r["ready_kernel_replay_us"] for r in receipts]
        key = dict(model=model,B=1,H=h,C=c["C"],route=route)
        ready_ideal = float(c["ready_attn_us"])/layers
        ready_measure = median(times)
        longest_us = 1e6*heavy/sm_peak
        gpu_clock=device_clocks.get(model)
        gpu_clock_floor=heavy/(4096*gpu_clock)*1e6 if gpu_clock else None
        summaries.append(dict(**key, heads=heads, q_tile_rows=bm, kv_tile_rows=bn, head_dim=dim, owning_ctas=owner_count,
                              helper_ctas=15*8-owner_count, cluster_count=15,
                              useful_attn_flops=useful, issued_attn_flops=scheduled, max_per_owner_flops=heavy,
                              issued_useful_ratio=scheduled/useful,
                              request_device_property_hz=gpu_clock, device_clock_longest_owner_floor_us=gpu_clock_floor,
                              device_clock_floor_share_of_ready_gap_pct=100*(gpu_clock_floor-ready_ideal)/(ready_measure-ready_ideal) if gpu_clock else None,
                              ref_tensor_sm_ghz=frequency/1e9, ref_sm_peak_TFLOPs=sm_peak/1e12,
                              ref_owner_grid_peak_TFLOPs=sm_peak*owner_count/1e12,
                              full_gpu_tensor_only_us=1e6*scheduled/roof.sol.HW["tensor"],
                              owner_grid_tensor_floor_us=1e6*scheduled/(sm_peak*owner_count),
                              longest_owner_tensor_floor_us=1e6*heavy/sm_peak,
                              longest_owner_tensor_cycles=heavy//4096,
                              ready_roofline_us=ready_ideal,
                              ready_replay_to_roof_ratio=ready_measure/ready_ideal,
                              ready_replay_to_owner_floor_ratio=ready_measure/longest_us,
                              geometry_floor_extra_us=longest_us-ready_ideal,
                              geometry_floor_share_of_ready_gap_pct=100*(longest_us-ready_ideal)/(ready_measure-ready_ideal),
                              ready_remainder_above_owner_floor_us=ready_measure-longest_us,
                              ready_kernel_replay_us=median(times), ready_min_us=min(times), ready_max_us=max(times),
                              medians_count=len(times),binary_sha256=c["binary_sha256"]))
        for o in owners:
            owner_rows.append(dict(**key, per_head_repeat=heads, **o,ref_sm_peak_TFLOPs=sm_peak/1e12,
                                   ideal_compute_us=1e6*o["scheduled_tensor_flops"]/sm_peak))
    write(args.out/"geometry.csv", summaries)
    write(args.out/"query_owners.csv", owner_rows)
    write(args.out/"released_ready_attention.csv", benches)


if __name__ == "__main__":
    main()
