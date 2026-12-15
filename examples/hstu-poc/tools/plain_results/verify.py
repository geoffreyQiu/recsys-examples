"""Verify physical coverage, matched controls, model identities and selected trace receipts."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
from math import isclose
from pathlib import Path

MODELS = ("S", "M", "L")
BATCHES = (1, 2, 4, 8, 16, 32)
COARSE = (512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768)
HISTORIES = (512, 640, 768, 896, 1024, 1152, 1280, 1536, 1792, 1920, 2048, 2176,
             2304, 2560, 2816, 3072, 3584, 4096, 4224, 6144, 8192, 12288, 16384, 24576, 32768)
DENSE = range(512, 32769, 128)
MODES = ("verbs.b.5a", "verbs.t4s.tile", "raw.pl.tile")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def close(x, y, group):
    require(isclose(float(x), float(y), rel_tol=2e-10, abs_tol=1e-12), f"{group}: {x} != {y}")


def shape(r):
    return (r["model"], int(r.get("B", r.get("batch", 1))), int(r.get("H", r.get("history"))))


def index(rows, keys, expected, label):
    found = {keys(r): r for r in rows}
    require(len(found) == len(rows) and found.keys() == expected, f"{label}: duplicate or missing points")
    return found


def rates(r, flops, intensity, ideal, measured):
    work = int(r[flops])
    close(r[intensity], work / int(r["modeled_HBM_bytes"]), "arithmetic intensity")
    close(r[ideal], work / (float(r["sol_ms"]) * 1e9), "modeled TFLOP/s")
    if r["measured_ms"]:
        close(r[measured], work / (float(r["measured_ms"]) * 1e9), "measured TFLOP/s")
        require(int(r["samples"]) > 0, "empty measurement")
    else:
        require(not r[measured], "unmeasured history with measured rate")


def bf16(directory, candidates):
    observations = read(directory / "observations.csv")
    obs = {(*shape(r), r["mode"]): r for r in observations}
    require(len(obs) == len(observations), "duplicate BF16 observation")
    for r in observations:
        require(int(r["C"]) == candidates and int(r["samples"]) >= 8, "wrong BF16 candidate count or sample count")
    matrix = index(read(directory / "matrix.csv"), shape, set(product(MODELS, BATCHES, COARSE)), "BF16 matrix")
    for s, r in matrix.items():
        physical = [obs[(*s, m)] for m in MODES]
        require(len({v["score_sha256"] for v in physical}) == 1, f"BF16 output mismatch at {s}")
        require(len({obs[(*s,m)]["gpu"] for m in (*MODES,"recompute","local")}) == 1, f"BF16 GPU mismatch at {s}")
        for mode, col in zip((*MODES, "recompute", "local"), ("basic_ms", "tile_ms", "raw_ms", "recompute_ms", "local_ms")):
            close(r[col], obs[(*s,mode)]["mean_ms"], "BF16 matrix observation")
        require(all(v["checked_bad_words"] == "0" for v in physical), f"wrong KV words at {s}")
        close(r["ratio"],float(r["recompute_ms"])/min(float(r[k]) for k in ("basic_ms","tile_ms","raw_ms")), "fastest fetch")
    for model,n in zip(MODELS, (54, 49, 58)):
        rows = read(directory / f"{model.lower()}-c{candidates}-roofline.csv")
        grid=index(rows,lambda r:(*shape(r),r["workflow"]),
                   set(product((model,), BATCHES, DENSE, ("fetch","recompute"))), "BF16 roofline")
        timed = Counter()
        for (m,b,h,arm),r in grid.items():
            rates(r,"tensor_FLOPs","intensity","sol_rate","measured_rate")
            o=obs.get((m,b,h,MODES[1] if arm=="fetch" else "recompute"))
            require(bool(o)==bool(r["measured_ms"]),"BF16 data/model flag mismatch")
            if o:
                close(r["measured_ms"],o["mean_ms"],"BF16 roofline observation")
                timed[b,arm]+=1
        require(set(timed.values())=={n} and len(timed)==12,"incomplete dense BF16 physical history grid")
    print(f"BF16 C{candidates}: 216 matrix cells and 966 measured paired roofline shapes")


def fp8(directory):
    expected = set(product(MODELS, BATCHES, HISTORIES))
    fastest=index(read(directory/"fastest/fastest-vs-basic.csv"),shape,expected,"FP8 transport grid")
    pairs=index(read(directory/"breakeven/breakeven-matrices.csv"),lambda r:(r["comparison"],*shape(r)),
                {(k,*s) for s in expected for k in ("cpu-tile","fastest-of-three")},"FP8 paired matrices")
    controls={(shape(r),int(r["producer_cap"]),int(r["consumer_cap"])):r for r in
              read(directory/"recompute-final-controls.csv") if r["producer"]=="native BF16"}
    obs=index(read(directory/"observations.csv"),lambda r:(*shape(r),r["workflow"]),
              {(*s,arm) for s in expected for arm in ("fetch","recompute")},"FP8 observations")
    for s,r in fastest.items():
        names=dict(zip(MODES,("basic","cpu_tile","raw_tile")))
        means={m:float(r[f"{v}_ms"]) for m,v in names.items()}
        require(r["strict_fastest"]==min(means,key=means.get),"incorrect strict transport")
        require(r["displayed_mode"]==next(m for m in MODES if means[m]<=min(means.values())*1.0046),"transport tie rule")
        for k in ("fastest-of-three","cpu-tile"):
            p=pairs[(k,*s)]
            mode=r["strict_fastest"] if k=="fastest-of-three" else MODES[1]
            require(p["fetch_mode"]==mode,f"wrong transport at {s}")
            c=controls[s,int(p["producer_reg"]),int(p["math_reg"])]
            require(c["binary_sha256"]==p["recompute_binary_sha256"] and r[names[mode]+"_binary_sha256"]==p["fetch_binary_sha256"],"unmatched native control")
            close(p["fetch_ms"],means[mode],"FP8 measured fetch")
            close(p["recompute_ms"],c["host_mean_ms"],"matched native control")
            close(p["speedup"],float(p["recompute_ms"])/means[mode],"FP8 matrix ratio")
    roof=index(read(directory/"roof/speed-rooflines.csv"),lambda r:(*shape(r),r["workflow"]),
               set(product(MODELS,BATCHES,DENSE,("fetch","recompute"))),"FP8 roofline")
    for k,r in roof.items():
        rates(r,"useful_tensor_FLOPs","arithmetic_intensity","sol_TFLOPs","measured_TFLOPs")
        require((k in obs)==bool(r["measured_ms"]),"FP8 data/model flag mismatch")
        if k in obs:
            o=obs[k]
            require(o["mode"]==(MODES[1] if k[-1]=="fetch" else "recompute"),"incorrect roofline transport")
            close(r["measured_ms"],o["host_mean_ms"],"FP8 measured roofline")
    gates=read(directory/"readiness-gates.csv")
    require(sum(int(g["covered_shapes"]) for g in gates)==450 and
            all(g["bit_different"]=="0" and g["tagged_system"]==g["tagged_gpu"]=="True" for g in gates),"readiness validation")
    causes=index(read(directory/"breakeven/causes.csv"),shape,expected,"FP8 wire bounds")
    for s,r in causes.items():
        floor=int(roof[(*s,"fetch")]["wire_payload_bytes"])/(50e9*4096/4122)*1000
        close(r["wire_floor_ms"],floor,"packed wire floor")
        p=pairs[("cpu-tile",*s)]
        reason="fetch" if float(p["speedup"])>1 else ("wire" if floor>float(p["recompute_ms"]) else "unresolved")
        require(reason==r["classification"],"FP8 cause label")
    print("FP8 C1024: 450 three-transport cells, 900 matched observations, 9,108 dense modeled rows")
    return roof


def profiles(base, roof):
    expected=set(product(("S","M"),(1,),(512,1024,2048)))
    for name,arm,mean in (("fp8-fetch","fetch","mean_us"),("bf16-recompute","recompute","released_mean_us")):
        directory=base/name
        rows=index(read(directory/"release-check.csv"),shape,expected,"six release anchors")
        for s,r in rows.items():
            ref=roof[(*s,arm)]
            close(r[mean],float(ref["measured_ms"])*1000,"profile release anchor")
            require(r["binary_sha256"]==ref["binary_sha256"],"profile release binary mismatch")
        require((directory/"attention/attention-timelines.pdf").stat().st_size>10000,"missing attention timelines")
    print("Profiles: 12 native binary and request timing anchors agree with the measured rooflines")


def verify_checksums(root):
    for receipt in sorted(root.rglob("EVIDENCE.sha256")):
        for line in receipt.read_text().splitlines():
            expected, name = line.split("  ", 1)
            require(hashlib.sha256((receipt.parent/name).read_bytes()).hexdigest()==expected, f"{receipt.parent/name}: checksum mismatch")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",nargs="?",type=Path,default=Path(__file__).resolve().parents[2]/"results")
    args=parser.parse_args()
    for c in (1024,2048):
        bf16(args.results/"bf16"/f"c{c}",c)
    profiles(args.results/"profiles",fp8(args.results/"fp8/c1024"))
    verify_checksums(args.results)
