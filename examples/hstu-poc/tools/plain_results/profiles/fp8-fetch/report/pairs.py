"""Check variability and arm order in the physical / pre-delivered interleaved control."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean,median

from release import quantile


def main(root):
    with (root/"request/plain-replay.csv").open() as f:
        data=defaultdict(dict)
        for r in csv.DictReader(f):
            data[r["model"],int(r["H"])][int(r["replay"]),r["arm"]]=r
    out=[]
    for (m,h),group in sorted(data.items()):
        n=len(group)//2
        assert n==48
        for field in ("host_us","event_us"):
            d=[float(group[i,"physical"][field])-float(group[i,"all-ready"][field]) for i in range(n)]
            out.append(dict(model=m,H=h,metric=field,pairs=n,paired_median_us=median(d),paired_mean_us=fmean(d),
                            paired_q25_us=quantile(d,.25),paired_q75_us=quantile(d,.75),
                            live_first_median_us=median(d[::2]),ready_first_median_us=median(d[1::2])))
    with (root/"control-order-check.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    main(p.parse_args().results)
