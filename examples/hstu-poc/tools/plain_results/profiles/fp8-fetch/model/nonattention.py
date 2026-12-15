"""Compare stock live request projection groups with the published bundled operator SoL."""
import argparse
import csv
import gzip
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

from ideal_schedule import ROOT, roof, write

PHASES={"pre_attention_projection":"g1", "post_attention_projection":"g2"}


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--request",type=Path,default=ROOT/"outputs/fp8-b1-gap-c1024/request")
    args.add_argument("--out",type=Path,default=ROOT/"outputs/fp8-b1-gap-c1024/model")
    args.add_argument("--raw",type=Path,help="Raw job directory with stock Nsight SQLite traces.")
    a = args.parse_args()
    summaries={(r["model"], r["H"]):r for r in rows(a.request/"summary.csv") if r["arm"]=="physical"}
    jobs={r["job"] for r in summaries.values()}
    assert len(jobs)==1
    raw=a.raw or roof.PROJECT/"work/fp8-b1-gap/request/raw"/jobs.pop()
    copies={}
    for model in ("S","M"):
        db=sqlite3.connect(f"file:{raw}/{model}-nodes.sqlite?mode=ro&immutable=1",uri=True)
        query="""select distinct graphNodeId, bytes, label from CUPTI_ACTIVITY_KIND_MEMCPY
                 join ENUM_CUDA_MEMCPY_OPER on copyKind=id where graphNodeId != 0"""
        for node,sz,direction in db.execute(query):
            key=model,str(node)
            if key in copies and copies[key]!=(sz,direction): raise ValueError((key,sz,direction))
            copies[key]=(sz,direction)
        db.close()
    syms={r["symbol_id"]:r["demangled"] for r in rows(a.request/"symbols.csv")}
    kernels=defaultdict(list)
    for r in rows(a.request/"kernels.csv.gz"):
        key=(r["model"],r["H"])
        if r["arm"]=="physical" and r["replay"]==summaries[key]["replay"]:
            kernels[key,r["phase"]].append(r)
    ideal=defaultdict(float)
    for r in rows(a.out/"operations.csv"):
        if r["schedule"]=="wire":
            ideal[(r["model"],r["H"]),r["phase"]]+=float(r["duration_us"])
    proj, launches, phase_rows = [], [], []
    for key,meta in sorted(summaries.items(),key=lambda item:(item[0][0],int(item[0][1]))):
        m,h=key
        layers,hidden,heads,dim=roof.sol.CFG[m]
        c=1024
        for phase in ("embedding", *PHASES, "scatter", "gather", "head"):
            sel=kernels[key,phase]
            measured=sum(float(r["duration_us"]) for r in sel)
            stamp=dict(model=m,B=1,H=h,C=c,arm="physical",replay=meta["replay"],job=meta["job"],phase=phase)
            phase_rows.append(dict(**stamp,kernels=len(sel),measured_gpu_active_us=measured,
                                   ideal_request_us=ideal[key,phase],excess_us=measured-ideal[key,phase]))
            if phase not in PHASES:
                continue
            n,k=(4*hidden,hidden) if PHASES[phase]=="g1" else (hidden,heads*dim)
            F=2*c*n*k
            layer_demand=next(op for op in roof.sol.ops_fetch(m,1,int(h),c) if op["layer"]==0 and op["part"]==PHASES[phase])
            assert F==layer_demand["flops"]
            by_symbol=defaultdict(list)
            gemm_us=0.;gemm_calls=0
            for r in sel:
                full=syms[r["symbol_id"]].lower()
                isgemm=any(t in full for t in ("gemm","nvjet_","s168","xmma","sm90_x"))
                if isgemm:
                    gemm_us+=float(r["duration_us"]);gemm_calls+=1

                copy_info=copies[m,r["node"]] if r["short"]=="CUDA memcpy" else ("","")
                by_symbol[r["symbol_id"],r["grid"],r["block"],isgemm,copy_info].append(r)
            assert gemm_calls==layers and measured >= gemm_us
            for (sid,grid,block,isgemm,copy_info),rs in by_symbol.items():
                total=sum(float(r["duration_us"]) for r in rs)
                ctas=math.prod(map(int,grid.split('x')))
                launches.append(dict(**stamp,symbol_id=sid,short=rs[0]["short"],grid=grid,block=block,ctas=ctas,copy_bytes=copy_info[0],copy_direction=copy_info[1],
                                     is_projection_gemm=int(isgemm),runs_in_request=len(rs),gpu_active_total_us=total,
                                     mean_per_launch_us=total/len(rs),demangled=syms[sid]))
            grids={r['grid'] for r in sel if any(t in syms[r["symbol_id"]].lower()
                    for t in ("gemm","nvjet_","s168","xmma","sm90_x"))}
            gemm_avg=gemm_us/layers
            proj.append(dict(**stamp,layers=layers,M=c,N=n,K=k,gemm_grid="; ".join(sorted(grids)),
                             useful_gemm_GFLOPs=F/1e9,nominal_gemm_peak_us=F/roof.sol.HW["tensor"]*1e6,
                             modeled_bundle_HBM_MiB=layer_demand["hbm"]/2**20,
                             modeled_bundle_ideal_us_per_layer=ideal[key,phase]/layers,
                             native_bundle_us_per_layer=measured/layers,native_gemm_us_per_layer=gemm_avg,
                             native_non_gemm_us_per_layer=(measured-gemm_us)/layers,
                             native_gemm_TFLOPs=F/gemm_avg/1e6,observed_launches_per_layer=len(sel)/layers,
                             native_bundle_us_all_layers=measured,ideal_bundle_us_all_layers=ideal[key,phase],
                             excess_us_all_layers=measured-ideal[key,phase]))
    assert len(phase_rows)==36 and len(proj)==12
    write(a.out/"nonattention-phases.csv",phase_rows)
    write(a.out/"projections.csv",proj)
    write(a.out/"projection-launches.csv",launches)


if __name__ == "__main__":
    main()
