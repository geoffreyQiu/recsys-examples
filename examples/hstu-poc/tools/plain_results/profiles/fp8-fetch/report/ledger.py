"""Cross-check stock node durations against a separate same-allocation plain timing anchor."""
import argparse
import csv
from pathlib import Path


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def main(out):
    data=read(out/"request-ledger.csv")
    summary=read(out/"request/summary.csv")
    cols={"attention":["attention"],"projections":["pre_attention_projection","post_attention_projection"],
          "scatter":["scatter"],"embedding_gather_head":["embedding","gather","head"],"setup":["graph_setup"]}
    rows=[]
    for m in "SM":
        for h in (512,1024,2048):
            key=lambda r:r["model"]==m and r["H"]==str(h) and r["arm"]=="physical"
            native=next(r for r in summary if key(r))
            phases={r["phase"]:r for r in data if key(r)}
            ideal=sum(float(r["ideal_us"]) for r in phases.values())
            anchor=float(native["stock_plain_mean_us"])
            row=dict(model=m,H=h,plain_stock_host_us=anchor,modeled_us=ideal,plain_gap_us=anchor-ideal)
            for name,ph in cols.items():
                for new,src in (("measured","measured_trace_us"),("ideal","ideal_us"),("delta","difference_us")):
                    row[f"{name}_{new}_us"]=sum(float(phases[p][src]) for p in ph)
            row["origin_mismatch_and_untraced_residual_us"]=row["plain_gap_us"]-sum(row[n+"_delta_us"] for n in cols)
            row["whole_profiled_request_us"]=float(native["profile_host_us"])
            rows.append(row)
    with (out/"stock-request-groups.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    main(p.parse_args().results)
