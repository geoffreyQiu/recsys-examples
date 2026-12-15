"""Compare timed consumer stages on the same output across independently probed replays."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from compare import CASES, key, read, write


def main(out):
    samples=read(out/"attention/phase-comparison.csv")
    import csv,gzip
    with gzip.open(out/"attention/layer-spans.csv.gz","rt",newline="") as f:spans=list(csv.DictReader(f))
    requests={key(a):a for a in read(out/"request/summary.csv")}
    field={1:"stage_wait",2:"mask_silu_cast",3:"qk_pv",4:"wg_scheduler",5:"empty_timer"}
    grouped=defaultdict(dict)
    for r in samples:
        grouped[(*key(r),int(r["query"]))][int(r["mode"])]=r
    out_rows=[]
    for m,h in CASES:
        req=requests[m,h];native=float(req["native_nsight_median_layer_us"])
        qs=[((h+1024)//128-1,"last candidate"),(h//128,"first candidate"),(h//128-1,"last history")]
        for q,label in qs:
            modes=grouped[m,h,q]
            if set(modes)!=set(field):raise ValueError((m,h,q,set(modes)))
            period=[float(z["span_us"]) for z in spans if key(z)==(m,h) and int(z["query_probe"])==q
                    and z["kind"]=="sparse" and int(z["mode"]) in (1,2,3,4)]
            detail=[float(z["span_us"]) for z in spans if key(z)==(m,h) and int(z["query_probe"])==q and z["kind"]=="detail"]
            row=dict(model=m,H=h,output=label,query=q,cta=modes[1]["cta"],tiles=modes[1]["native_key_tiles"],
                     sampled_walks_per_phase=modes[1]["sampled_WG_layer_walks"],stock_attention_us=native,
                     sparse_span_us=median(period),detail_span_us=median(detail))
            for mode,name in field.items():
                r=modes[mode]
                for scope in ("total","candidate","history"):
                    row[f"{name}_{scope}_us"]=float(r["sparse_"+scope+"_us"])
            row["largest_sampled_phase"]=max((1,2,3,4),key=lambda i:float(modes[i]["sparse_total_us"]))
            row["largest_sampled_phase"]=modes[row["largest_sampled_phase"]]["phase"]
            row["sparse_vs_stock_pct"]=100*(row["sparse_span_us"]/native-1)
            row["detail_vs_stock_pct"]=100*(row["detail_span_us"]/native-1)
            out_rows.append(row)
    write(out/"consumer-phases.csv",out_rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    main(p.parse_args().root)
