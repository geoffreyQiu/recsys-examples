"""Cross-check the published request means, native binary identity, and rotating-bank validation."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median, fmean


def quantile(samples, fraction):
    data=sorted(samples)
    index=(len(data)-1)*fraction
    lo=int(index)
    return data[lo]+(data[min(lo+1,len(data)-1)]-data[lo])*(index-lo)


def main(results,source):
    with (results/"model/cases.csv").open() as f:
        cases=list(csv.DictReader(f))
    out=[]
    for case in cases:
        m, h = case["model"],int(case["H"])
        path=source/(m+".jsonl")
        rows=[]
        for line in path.open():
            r=json.loads(line)
            if r["arm"]=="installed" and (r["model"],r["B"],r["H"],r["C"])==(m,1,h,1024):
                rows.append(r)
        assert [r["block"] for r in rows]==list(range(3))
        assert all(r["binary_sha256"]==case["binary_sha256"] and r["captured_layers"]==int(case["layers"])
                   and r["mode"]=="verbs.t4s.tile" and r["producer"]==case["producer"] for r in rows)
        samples=[v*1000 for r in rows for v in r["host_samples_ms"]]
        assert len(samples)==144 and abs(fmean(samples)-float(case["measured_us"]))<1e-6
        means=[fmean(r["host_samples_ms"])*1000 for r in rows]
        out.append(dict(model=m,H=h,job=rows[0]["job"],source=str(path),mode=rows[0]["mode"],
                        producer=case["producer"],binary_sha256=case["binary_sha256"],blocks=len(rows),
                        samples=len(samples),mean_us=fmean(samples),p10_us=quantile(samples,.10),
                        median_us=median(samples),p90_us=quantile(samples,.90),
                        min_block_mean_us=min(means),max_block_mean_us=max(means),
                        bank_digests=len(set(rows[0]["reference_digests"]))))
    with (results/"release-check.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("source",type=Path)
    a=p.parse_args()
    main(a.results,a.source)
