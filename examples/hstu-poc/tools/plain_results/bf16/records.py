"""Validate the measured host-clock rows and candidate and history shapes."""
import json
from math import isfinite, isclose
from statistics import mean
from grid_spec import BASIC, RAW, TILE, COARSE, BATCHES, test_histories
KV={"S":6144,"M":32768,"L":65536}
WIRE=50e9*4096/4122

def read_model(path,model,candidates):
    data={}
    for file in sorted(path.glob(model+"-*.jsonl")):
        for line in file.open():
            r=json.loads(line)
            b,h,mode=r["B"],r["L"],r["mode"]
            assert r["model"]==model and r["C"]==candidates
            assert r["score_count"]==b*candidates*8 and r["clock"]=="host" and r["isolated"]
            samples=r["host_samples_ms"]
            assert 8<=r["n"]==len(samples)<=64 and all(isfinite(s) and s>0 for s in samples)
            assert isclose(r["host_mean_ms"],mean(samples),rel_tol=1e-10)
            if mode in (TILE,BASIC,RAW,"basic-repeat"):
                assert r["check_bad_words"]==0 and r["bytes"]==KV[model]*b*h
            key=b,h,mode
            if key in data:raise ValueError(f"duplicate {model} {key}")
            data[key]=r
    expected={(b,h,m) for b in BATCHES for h in test_histories(model) for m in (TILE,"recompute")}
    expected.update((b,h,m) for b in BATCHES for h in COARSE for m in (BASIC,RAW,"local"))
    expected.update((b,h,"basic-repeat") for b in BATCHES if b<=8 for h in COARSE if h<=4096)
    if set(data)!=expected:
        raise ValueError(f"{model}: missing {sorted(expected-set(data))[:12]}, unexpected {sorted(set(data)-expected)[:5]}")
    for b in BATCHES:
        for h in COARSE:
            group=[data[b,h,m] for m in (BASIC,TILE,RAW,"recompute","local")]
            if len({r["gpu"] for r in group})!=1:raise ValueError(f"GPU mismatch at {model} B{b} H{h}")
            if len({r["score_sha256"] for r in group[:3]})!=1:raise ValueError(f"Fetch output mismatch at {model} B{b} H{h}")
    return data
