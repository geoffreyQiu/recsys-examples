"""Validate the S/M/L B1/4K wait trace and reduce simultaneous waits in elapsed GPU time."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median


def check(condition, message):
    if not condition:
        raise ValueError(message)


def merged(intervals):
    """Union sorted half-open intervals in the shared GPU timebase (ns)."""
    result = []
    for lo, hi in sorted(intervals):
        if hi == lo:
            continue
        if result and lo <= result[-1][1]:
            result[-1] = (result[-1][0], max(hi, result[-1][1]))
        else:
            result.append((lo, hi))
    return result


def intersection(first, second):
    a, b = merged(first), merged(second)
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def duration_us(intervals):
    return sum(b - a for a, b in intervals) / 1000


def quantile(values, fraction):
    values = sorted(values)
    k = (len(values) - 1) * fraction
    i = int(k)
    return values[i] + (k - i) * (values[min(i + 1, len(values) - 1)] - values[i])


def get_interval(record, prefix, limits):
    a, b = record[prefix + "_begin_ns"], record[prefix + "_end_ns"]
    check((a is None) == (b is None), f"Incomplete {prefix} timestamp")
    if a is None:
        return None
    check(limits[0] <= a <= b <= limits[1], f"{prefix} timestamps outside enclosing interval")
    return a, b


GROUPS = {"producer": "RDMA", "consumer_k": "K", "consumer_v": "V"}


def replay_metrics(sample, tags, geometry):
    rows_per_tile = geometry["kv_rows_per_block"]
    history_tiles = set(range(4096 // rows_per_tile))
    tiles_per_step = geometry["delivery_rows"] // rows_per_tile
    ctas = sample["ctas"]
    expected = {(u, h, q) for u in range(1) for h in range(geometry["heads"]) for q in range(geometry["query_blocks"])}
    actual = {(c["user"], c["head"], c["query_block"]) for c in ctas}
    check(actual == expected and len(ctas) == len(expected), "Incomplete logical CTA set")
    entry, exit_time = sample["attn"][0][:2]
    dispatch = sample["dispatch"][0]
    check(dispatch <= entry <= exit_time, "Reversed layer endpoints")
    waits = {key: [] for key in GROUPS}
    candidate = {key: [] for key in GROUPS}
    same_cta = []
    same_cta_all = []
    same_cta_candidate = []
    same_tile = []
    same_step = []
    lanes, events = [], []
    ready_status = {"bypassed": 0, "first_ready": 0, "blocked": 0}
    sm_ids, blocks = set(), set()
    publications = [t for l, step, t in sample["cpu"]["ev"] if l == 0 and step == 32]
    check(len(publications) == 1, "Missing final layer publication")
    publication = publications[0]
    updates=[step for layer,step,t in sample["cpu"]["ev"] if layer==0]
    check(updates and updates[-1]==32 and all(a<b for a,b in zip([0]+updates,updates)), "Invalid progress history")
    history_math, math_during_later_wait, completed_tiles = [], [], []
    for cta in ctas:
        groups = cta["warpgroups"]
        check(sorted(g["warpgroup"] for g in groups) == [0, 1], "Missing consumer workgroup")
        p = cta["producer"]
        check(p["warpgroup"] == 0, "Unexpected producer warpgroup")
        check(all((g["sm"], g["block"]) == (p["sm"], p["block"]) for g in groups),
              "Physical CTA coordinates differ between producer and consumers")
        sm_ids.add(p["sm"])
        blocks.add(tuple(p["block"]))
        ident = dict(**tags, user=cta["user"], head=cta["head"], query_block=cta["query_block"],
                     sm=p["sm"], cuda_block="/".join(map(str, p["block"])))
        rdma = {}
        pk = cta["producer_checks"]
        check(len({r["n_block"] for r in pk}) == len(pk) and history_tiles <= {r["n_block"] for r in pk},
              "Missing or duplicate producer history tile")
        for r in pk:
            n = r["n_block"]
            iv = get_interval(r, "rdma_wait", (r["begin_ns"], r["end_ns"]))
            polls = r["poll_count"]
            check(polls >= 0 and ((iv is not None) == (polls >= 2)), "Producer polling classification mismatch")
            if n in history_tiles:
                ready_status["blocked" if iv else "first_ready" if polls else "bypassed"] += 1
            if iv:
                check(n in history_tiles, "RDMA gate unexpectedly blocked on local candidate rows")
                rdma[n] = iv
                waits["producer"].append(iv)
                events.append(dict(**ident, lane="producer", warpgroup=0, tile=n, resource="RDMA",
                                   begin_ns=iv[0], end_ns=iv[1], duration_us=(iv[1]-iv[0])/1000))
        lanes.append(dict(**ident, lane="producer", warpgroup=0, resource="RDMA",
                          history_checks=len(history_tiles), history_blocked=len(rdma), history_wait_us=duration_us(rdma.values()),
                          candidate_blocked=0, candidate_wait_us=0.0))

        def required_step(n):
            return 32 if tags["arm"] == "layer" else 32 - n // tiles_per_step
        producer_by_step = {}
        for n, interval in rdma.items():
            producer_by_step.setdefault(required_step(n), []).append(interval)
        local_hist, local_candidate = [], []
        for g in groups:
            boundaries = g["begin_ns"], g["end_ns"]
            tiles = g["tiles"]
            completed_tiles.append(sum(t["pv_end_ns"] <= publication for t in tiles if t["n_block"] in history_tiles))
            for t in tiles:
                if t["n_block"] not in history_tiles:
                    continue
                math = [(t[p+"_begin_ns"], t[p+"_end_ns"]) for p in ("qk","pv")]
                history_math.extend(math)
                later = [iv for n, iv in rdma.items() if n < t["n_block"]]
                math_during_later_wait.extend(intersection(math, later))
            ids = [t["n_block"] for t in tiles]
            check(history_tiles <= set(ids) and len(set(ids)) == len(ids), "Missing or duplicate consumer history tile")
            for phase, key in (("k", "consumer_k"), ("v", "consumer_v")):
                h_waits, c_waits = [], []
                for t in tiles:
                    n = t["n_block"]
                    iv = get_interval(t, phase + "_wait", boundaries)
                    if iv is None:
                        continue
                    if n in history_tiles:
                        h_waits.append(iv)
                        same_step.extend(intersection([iv], producer_by_step.get(required_step(n), [])))
                        if n in rdma:
                            same_tile.extend(intersection([iv], [rdma[n]]))
                    else:
                        c_waits.append(iv)
                    events.append(dict(**ident, lane="consumer", warpgroup=g["warpgroup"], tile=n,
                                       resource=phase.upper(), begin_ns=iv[0], end_ns=iv[1],
                                       duration_us=(iv[1]-iv[0])/1000))
                local_hist.extend(h_waits)
                local_candidate.extend(c_waits)
                waits[key].extend(h_waits)
                candidate[key].extend(c_waits)
                lanes.append(dict(**ident, lane="consumer", warpgroup=g["warpgroup"], resource=phase.upper(),
                                  history_checks=len(history_tiles), history_blocked=len(h_waits),
                                  history_wait_us=duration_us(h_waits), candidate_blocked=len(c_waits),
                                  candidate_wait_us=duration_us(c_waits)))
        same_cta.extend(intersection(rdma.values(), local_hist))
        same_cta_candidate.extend(intersection(rdma.values(), local_candidate))
        same_cta_all.extend(intersection(rdma.values(), local_hist + local_candidate))
    result = dict(**tags, useful_ctas=len(blocks), useful_sms=len(sm_ids),
                  layer_span_us=(exit_time-entry)/1000, dispatch_to_exit_us=(exit_time-dispatch)/1000,
                  traced_request_us=sample["host"][3]/1000,
                  **{"producer_" + k: v for k, v in ready_status.items()})
    before = [(entry, publication)] if entry < publication else []
    result.update(publication_count=len(updates), max_chunks_per_publication=max(b-a for a,b in zip([0]+updates,updates)),
                  chunks_ready_at_dispatch=max([0]+[n for l,n,t in sample["cpu"]["ev"] if l==0 and t<=dispatch]),
                  math_before_final_pub_us=duration_us(intersection(history_math, before)),
                  same_cta_math_with_later_rdma_wait_us=duration_us(intersection(math_during_later_wait, before)),
                  completed_tiles_before_pub_min=min(completed_tiles), completed_tiles_before_pub_max=max(completed_tiles),
                  first_hist_math_from_dispatch_us=(min(a for a,b in history_math)-dispatch)/1000,
                  post_publication_tail_us=(exit_time-publication)/1000)
    for key, resource in GROUPS.items():
        intervals = waits[key]
        resource_lanes = [r["history_wait_us"] for r in lanes if r["resource"] == resource]
        result.update({key+"_sum_us": duration_us(intervals), key+"_union_us": duration_us(merged(intervals)),
                       key+"_blocked_checks": len(intervals), key+"_lane_p50_us": median(resource_lanes),
                       key+"_lane_p90_us": quantile(resource_lanes, .9),
                       key+"_candidate_union_us": duration_us(merged(candidate[key])),
                       key+"_all_union_us": duration_us(merged(intervals + candidate[key])),
                       key+"_all_sum_us": duration_us(intervals + candidate[key])})
    consumer = merged(waits["consumer_k"] + waits["consumer_v"])
    candidate_waits = merged(candidate["consumer_k"] + candidate["consumer_v"])
    consumer_all = merged(consumer + candidate_waits)
    result["consumer_kv_union_us"] = duration_us(consumer)
    result["consumer_candidate_kv_union_us"] = duration_us(candidate_waits)
    result["consumer_all_kv_union_us"] = duration_us(consumer_all)
    result["producer_any_consumer_simultaneous_union_us"] = duration_us(intersection(waits["producer"], consumer_all))
    result["simultaneous_union_us"] = duration_us(intersection(waits["producer"], consumer))
    result["same_cta_any_consumer_simultaneous_union_us"] = duration_us(merged(same_cta_all))
    result["same_cta_candidate_consumer_simultaneous_union_us"] = duration_us(merged(same_cta_candidate))
    result["same_cta_simultaneous_union_us"] = duration_us(merged(same_cta))
    result["same_cta_same_step_simultaneous_union_us"] = duration_us(merged(same_step))
    result["same_cta_same_tile_simultaneous_union_us"] = duration_us(merged(same_tile))
    check(result["same_cta_same_tile_simultaneous_union_us"] <= result["same_cta_same_step_simultaneous_union_us"]
          <= result["same_cta_simultaneous_union_us"] <= result["simultaneous_union_us"],
          "Matched intersections must be subsets of broader overlaps")
    return result, lanes, events


def write_rows(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def analyze(run, out):
    def load(name):
        return json.loads((run / (name + ".json")).read_text())

    stock = load("anchor-stock")
    model = stock["model"]
    geometry = stock["geometry"]
    expected_bytes = {"S": 24, "M": 128, "L": 256}[model] * 1024**2
    check(stock["batch"] == 1 and stock["history"] == 4096 and stock["score_count"] == 2048, "Wrong workload")
    layer_controls = []
    replays, all_lanes, display_events, controls = [], [], [], []
    for kind in ("control", "physical"):
        for block in (1, 2):
            for arm in ("layer", "tile"):
                data = load(f"{kind}-{arm}-{block}")
                check((data["arm"], data["block"], data["kind"]) == (arm, block, kind), "Run identity mismatch")
                check(data["score_sha256"] == stock["score_sha256"] == data["calibration"]["fixed_score_sha256"],
                      "Score hash differs across implementations or traced recapture")
                check(data["check_bad_words"] == 0 and data["bytes"] == stock["bytes"] == expected_bytes and data["geometry"] == geometry and data["model"] == model, "KV data mismatch")
                check(data["gpu"] == stock["gpu"] and data["slurm_job"] == stock["slurm_job"],
                      "Unexpected GPU or allocation")
                check(len(data["trace"]) == 4, "Missing replays")
                spans, traced, tails = [], [], []
                for i, s in enumerate(data["trace"]):
                    entry, end = s["attn"][0][:2]
                    pubs = {l:t for l,step,t in s["cpu"]["ev"] if step == 32}
                    tails.append((end-pubs[0])/1000)
                    for l, stamps in enumerate(s["attn"]):
                        a,b=stamps[:2]
                        layer_controls.append(dict(kind=kind,block=block,replay=i+1,arm=arm,layer=l+1,
                                                   layer_span_us=(b-a)/1000, from_dispatch_us=(b-s["dispatch"][l])/1000,
                                                   after_pub_us=(b-pubs[l])/1000 if l in pubs else None))
                    spans.append((end-entry)/1000)
                    traced.append(s["host"][3]/1000)
                    if kind == "physical":
                        row, lanes, ev = replay_metrics(s, dict(block=block, replay=i+1, arm=arm), geometry)
                        replays.append(row)
                        all_lanes.extend(lanes)
                        if block == 1 and i == 0:
                            display_events.extend(ev)
                controls.append(dict(kind=kind, block=block, arm=arm,
                                     untraced_request_us=data["host_mean_ms"]*1000,
                                     median_traced_request_us=median(traced), median_layer_span_us=median(spans), median_post_publication_tail_us=median(tails)))
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out/"all-layer-timings.csv", layer_controls)
    write_rows(out/"wait-replays.csv", replays)
    write_rows(out/"wait-lanes.csv", all_lanes)
    write_rows(out/"wait-controls.csv", controls)
    write_rows(out/"wait-displayed-blocked-events.csv.gz", display_events)
    medians = {}
    for arm in ("layer", "tile"):
        subset = [r for r in replays if r["arm"] == arm]
        medians[arm] = {key: median(r[key] for r in subset) for key in subset[0] if key not in ("arm", "block", "replay")}
    contrasts = {}
    aggregated = {}
    for kind in ("control", "physical"):
        aggregated[kind] = {}
        for arm in ("layer", "tile"):
            subset = [r for r in controls if r["kind"] == kind and r["arm"] == arm]
            aggregated[kind][arm] = {key: mean(r[key] for r in subset) for key in controls[0] if key.endswith("_us")}
        contrasts[kind] = {key: aggregated[kind]["layer"][key]-aggregated[kind]["tile"][key]
                           for key in aggregated[kind]["layer"]}
    overhead = {a:{k: aggregated["physical"][a][k]-aggregated["control"][a][k] for k in aggregated["control"][a]}
                for a in ("layer","tile")}
    math_balanced = {}
    for arm in ("layer","tile"):
        math_balanced[arm] = {k:mean([median([r[k] for r in replays if r["block"] == b and r["arm"] == arm]) for b in (1,2)])
                              for k in ("math_before_final_pub_us", "same_cta_math_with_later_rdma_wait_us")}
    summary = dict(model=model,geometry=geometry,math_block_balanced=math_balanced,job=stock["slurm_job"], gpu=stock["gpu"], traced_layer=1, displayed_pair=[1,1],
                   scope=f"Historical {geometry['kv_rows_per_block']}-row KV blocks unless a column explicitly includes candidate blocks. "
                         "Consumer K/V observations time waits on staged K/V. Only producer RDMA events directly test remote progress.",
                   displayed={r["arm"]:r for r in replays if r["block"]==1 and r["replay"]==1},
                   median_over_eight_replays=medians, timing_by_build_and_arm=aggregated,
                   layer_minus_tile_us=contrasts, physical_minus_control_us=overhead)
    (out/"wait-summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = analyze(args.run, args.output)
    print(json.dumps(summary["layer_minus_tile_us"], indent=2))
