"""Resolve the published native FP8 request model into additive kernel and tile intervals."""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "work/fp8-followup/roof"))
import model as roof


def write(path, rows):
    with path.open("w", newline="") as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def schedule(published, resident=False):
    model, h, route = published["model"], int(published["H"]), published["producer"]
    layers, _, _, dim = roof.sol.CFG[model]
    _, tile, _, _ = roof.sol.geometry(model)
    policy = roof.sharing(model, 1, h, route)
    nt = h // tile
    nshared = policy.shared_count
    assert nshared > 0 and len(policy.share) == nt
    HW, LAT = roof.sol.HW, roof.sol.LAT
    pub = roof.publication_rows(layers, 1, h)
    payload = roof.sol.kv_bytes(model, 1, h)
    layer_payload, tile_payload = payload // layers, payload // (layers * nt)
    private_decode = 2 * tile * dim * policy.owners
    helper_decode = 2 * tile * dim * policy.queues
    first = 0 if resident else LAT["t_rdma"]
    last = 0 if resident else first + payload / HW["nic"]
    run = "ready" if resident else "wire"
    key = dict(model=model, B=1, H=h, C=1024, schedule=run)
    segments, tiles, layer_rows = [], [], []
    demand_rows = []

    def service(t, arithmetic, memory):
        return max(arithmetic, roof.hbm_seconds(t, memory, first, last))

    def record(layer, phase, label, start, end):
        segments.append(dict(**key, layer=layer, phase=phase, label=label, start_us=start*1e6,
                             end_us=end*1e6, duration_us=(end-start)*1e6))

    t = LAT["t_in"]
    record("", "io", "input notification", 0., t)
    for op in roof.sol.ops_fetch(model, 1, h, 1024):
        part = op["part"]
        layer = "" if op["layer"] is None else op["layer"]
        tensor = op.get("scheduled_tensor_flops", op["flops"])
        fp32 = op["fp32"]
        if part == "ah":
            fp32 += nshared * (helper_decode - private_decode)
        demand_rows.append(dict(**key, layer=layer, part=part, name=op["name"],
                                useful_tensor_flops=int(op["flops"]), issued_tensor_flops=int(tensor),
                                hbm_read_write_bytes=int(op["hbm"]), fp32_instruction_demand=int(fp32),
                                sfu_instruction_demand=int(op["sfu"]), tensor_peak_us=1e6*tensor/HW["tensor"],
                                hbm_peak_us=1e6*op["hbm"]/HW["hbm"], fp32_peak_us=1e6*fp32/HW["fp32"],
                                sfu_peak_us=1e6*op["sfu"]/HW["sfu"]))
        if part == "ac":
            candidate, layer_start = op, t
            candidate_end = t + service(t, roof.arithmetic_time(op), op["hbm"])
            continue
        if part == "ah":
            owner, helper = candidate_end, layer_start
            native_fp32 = (op["fp32"] - nt*private_decode)/nt
            mma = op["scheduled_tensor_flops"]/nt/HW["tensor"]
            sfu = op["sfu"]/nt/HW["sfu"]
            shared_stage = max(mma, sfu, native_fp32/HW["fp32"])
            private_stage = max(mma, sfu, (native_fp32+private_decode)/HW["fp32"])
            wait_publication = wait_decode = history_work = 0.
            for index, shared in enumerate(reversed(policy.share)):
                previous = owner
                rows_received = min(h, math.ceil((index+1)*tile/pub)*pub)
                arrival = 0. if resident else first + (layer + rows_received/h)*layer_payload/HW["nic"]
                if shared:
                    helper_start = max(helper, arrival)
                    helper = helper_start + service(helper_start, helper_decode/HW["fp32"], tile_payload)
                    owner_start = max(previous, helper)
                    owner = owner_start + shared_stage
                else:
                    helper_start = None
                    owner_start = max(previous, arrival)
                    owner = owner_start + service(owner_start, private_stage, tile_payload)
                waited_wire = max(0., arrival - previous)
                waited_helper = owner_start - previous - waited_wire
                assert waited_helper >= -1e-17
                wait_publication += waited_wire
                wait_decode += waited_helper
                history_work += owner-owner_start
                ctile = nt-index-1
                tiles.append(dict(**key, layer=layer, consumption_index=index, history_tile=ctile,
                                  token_start=ctile*tile, token_end_exclusive=(ctile+1)*tile,
                                  publication_group_from_tail=(rows_received-1)//pub, shared=int(shared),
                                  published_us=arrival*1e6,
                                  helper_start_us=helper_start*1e6 if shared else "",
                                  helper_end_us=helper*1e6 if shared else "",
                                  owner_prev_end_us=previous*1e6, owner_start_us=owner_start*1e6,
                                  owner_end_us=owner*1e6, owner_wait_publication_us=waited_wire*1e6,
                                  owner_wait_helper_after_publication_us=waited_helper*1e6,
                                  owner_service_us=(owner-owner_start)*1e6))
            total_tensor = candidate["scheduled_tensor_flops"] + op["scheduled_tensor_flops"]
            combined = max(total_tensor/HW["tensor"], (candidate["fp32"]+fp32)/HW["fp32"],
                           (candidate["sfu"]+op["sfu"])/HW["sfu"])
            aggregate = layer_start + service(layer_start, combined, candidate["hbm"]+layer_payload)
            t = max(owner, helper, aggregate)
            extra = t-owner
            continue
        if part == "output":
            output_start = t
            t += service(t, roof.arithmetic_time(op), op["hbm"])
            components = dict(candidate_us=(candidate_end-layer_start)*1e6, wait_publication_us=wait_publication*1e6,
                              wait_helper_after_publication_us=wait_decode*1e6, history_owner_service_us=history_work*1e6,
                              aggregate_constraint_tail_us=extra*1e6, output_store_us=(t-output_start)*1e6)
            assert math.isclose(sum(components.values()), (t-layer_start)*1e6, abs_tol=1e-9)
            layer_rows.append(dict(**key, layer=layer, start_us=layer_start*1e6, end_us=t*1e6,
                                   attention_us=(t-layer_start)*1e6, **components))
            record(layer, "attention", "fused attention incl. output", layer_start, t)
            continue
        phases = {"g1":"pre_attention_projection", "g2":"post_attention_projection",
                  "scatter":"scatter", "gather":"gather"}
        phase = phases.get(part) or ("embedding" if op["name"] == "embedding" else "head")
        end = t + service(t, roof.arithmetic_time(op), op["hbm"])
        record(layer, phase, op["name"], t, end)
        t = end
    end = t+LAT["t_out"]
    record("", "io", "output notification", t, end)

    assert math.isclose(sum(r["duration_us"] for r in segments), end*1e6, abs_tol=1e-9)
    if not resident:
        assert math.isclose(end*1e3, float(published["sol_ms"]), rel_tol=1e-12)
    assert sum(r["hbm_read_write_bytes"] for r in demand_rows)+payload == int(published["modeled_HBM_bytes"])
    assert sum(r["useful_tensor_flops"] for r in demand_rows) == int(published["useful_tensor_FLOPs"])
    return dict(operations=segments, attention=layer_rows, tiles=tiles, operator_demand=demand_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--released", type=Path, default=ROOT / "outputs/fp8-followup-c1024/roof/speed-rooflines.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/fp8-b1-gap-c1024/model")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.released.open(newline="") as handle:
        cases = [r for r in csv.DictReader(handle) if r["workflow"] == "fetch" and r["B"] == "1"
                 and r["model"] in ("S", "M") and int(r["H"]) in (512, 1024, 2048)]
    assert len(cases) == 6
    records = defaultdict(list)
    for p in cases:
        m, h, B = p["model"], int(p["H"]), int(p["B"])
        layers, _, _, _ = roof.sol.CFG[m]
        tile = roof.sol.geometry(m)[1]
        policy = roof.sharing(m,B,h,p["producer"])
        summary = {k:p[k] for k in ("model","B","H","C","producer","producer_cap","consumer_cap","pub_rows",
                   "history_tiles","shared_tiles","useful_tensor_FLOPs","scheduled_tensor_FLOPs","modeled_HBM_bytes",
                   "wire_payload_bytes","DSM_BF16_payload_bytes","arithmetic_intensity","sol_TFLOPs","measured_TFLOPs",
                   "measurement_jobs","samples","blocks","binary_sha256")}
        summary.update(layers=layers, tile_rows=tile, owners=policy.owners, helper_queues=policy.queues,
                       wire_us=1e6*int(p["wire_payload_bytes"])/roof.sol.HW["nic"],
                       nic_startup_us=roof.sol.LAT["t_rdma"]*1e6, measured_us=1e3*float(p["measured_ms"]),
                       sol_us=1e3*float(p["sol_ms"]), gap_us=1e3*(float(p["measured_ms"])-float(p["sol_ms"])))
        for resident in (False, True):
            run = "ready" if resident else "wire"
            data = schedule(p, resident)
            for name, rows in data.items():
                if name != "operator_demand" or not resident:
                    records[name].extend(rows)
            summary[run+"_request_us"] = sum(op["duration_us"] for op in data["operations"])
            summary[run+"_attn_us"] = sum(op["attention_us"] for op in data["attention"])
            summary[run+"_other_us"] = sum(op["duration_us"] for op in data["operations"] if op["phase"] != "attention")
            for stage in ("candidate_us", "wait_publication_us", "wait_helper_after_publication_us",
                          "history_owner_service_us","aggregate_constraint_tail_us","output_store_us"):
                summary[run+"_"+stage] = sum(op[stage] for op in data["attention"])
        records["cases"].append(summary)
    for name, rows in records.items():
        write(args.output/(name+".csv"),rows)


if __name__ == "__main__":
    main()
