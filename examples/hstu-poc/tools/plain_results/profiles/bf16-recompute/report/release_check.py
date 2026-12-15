"""Reconstruct all six plain BF16 request means from the selected binary’s held-out trials."""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean, median


def main(project, destination):
    table=project/"results/fp8_followup_c1024/roof/speed-rooflines.csv"
    with table.open() as f:
        released={(r["model"],int(r["H"])):r for r in csv.DictReader(f)
                  if r["workflow"]=="recompute" and r["B"]=="1" and r["C"]=="1024"
                  and r["model"] in ("S","M") and int(r["H"]) in (512,1024,2048)}
    assert len(released)==6
    raw=project/"work/fp8-followup/data/registers/6864701"
    traces={k:[] for k in released}
    for path in sorted(raw.glob("final-[0-7].jsonl")):
        with path.open() as f:
            for line in f:
                r=json.loads(line)
                k=(r["model"],r["H"])
                if k not in released or r["B"]!=1 or r["C"]!=1024:continue
                for a in r["results"]:
                    if a["binary_sha256"]==released[k]["binary_sha256"] and a["arm"]==released[k]["producer"].split()[-1]:
                        traces[k].append((r,a,path))
    out=[]
    for (m,h),rec in sorted(released.items(),key=lambda k:("SM".index(k[0][0]),k[0][1])):
        sample=traces[m,h]
        assert sorted(r["block"] for r,a,p in sample)==[0,1,2]
        assert all(a["captured_layers"]==list(range(3 if m=="S" else 8)) for r,a,p in sample)
        times=[v*1000 for r,a,p in sample for v in a["host_ms"]]
        assert len(times)==int(rec["samples"]) and abs(fmean(times)-1000*float(rec["measured_ms"]))<1e-6
        assert len({a["score_sha256"] for r,a,p in sample})==1
        out.append(dict(model=m,H=h,B=1,C=1024,producer=rec["producer"],source=sample[0][2].name,
                        job=sample[0][0]["job"],score_sha256=sample[0][1]["score_sha256"],binary_sha256=rec["binary_sha256"],
                        samples=len(times),blocks=len(sample),released_mean_us=fmean(times),released_median_us=median(times),
                        min_block_mean_us=min(fmean(a["host_ms"])*1000 for r,a,p in sample),
                        max_block_mean_us=max(fmean(a["host_ms"])*1000 for r,a,p in sample),
                        released_sol_us=float(rec["sol_ms"])*1000,
                        useful_tensor_flops=rec["useful_tensor_FLOPs"],measured_TFLOPs=rec["measured_TFLOPs"],
                        sol_TFLOPs=rec["sol_TFLOPs"]))
    with destination.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path);p.add_argument("destination",type=Path)
    a=p.parse_args();main(a.project,a.destination)
