"""Decompose the real BF16 projection groups while preserving grouped resource bounds."""
import argparse
import csv
import gzip
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from recompute_sol import ROOT, PROJECT, write


def csv_rows(path):
    with (gzip.open(path,"rt",newline="") if path.suffix==".gz" else path.open(newline="")) as f:
        return list(csv.DictReader(f))


def categorize(symbol):
    symbol=symbol.lower()
    if any(tag in symbol for tag in ("gemm","nvjet_","s168","xmma","sm90_x")):return "gemm"
    if "layer_norm" in symbol:return "normalization"
    if "silu" in symbol:return "silu"
    if "mulfunctor" in symbol:return "gate_multiply"
    if "functor_add" in symbol:return "bias_add"
    if "memcpy" in symbol:return "copy"
    if "memset" in symbol or "fill" in symbol:return "initialization"
    return "other"


def copy_map(folder):
    result={}
    for m in ("S","M"):
        db=sqlite3.connect(f"file:{folder}/{m}-nodes.sqlite?mode=ro&immutable=1",uri=True)
        tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            query="""select distinct graphNodeId,bytes,label from CUPTI_ACTIVITY_KIND_MEMCPY
                     join ENUM_CUDA_MEMCPY_OPER on copyKind=id where graphNodeId!=0"""
            for node,n,direct in db.execute(query):
                k=m,str(node)
                if k in result and result[k]!=(n,direct):raise ValueError((k,n,direct))
                result[k]=(n,direct)
        db.close()
    return result


def md_table(labels,rows):
    return "\n".join(["| "+" | ".join(labels)+" |","|"+"|".join("---" for _ in labels)+"|",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT/"outputs/bf16-b1-recompute-gap-c1024")
    parser.add_argument("--raw",type=Path)
    a=parser.parse_args(); req=a.root/"request";out=a.root/"model"
    sums={(r["model"],int(r["H"])):r for r in csv_rows(req/"summary.csv")}
    jobs={r["job"] for r in sums.values()}; assert len(jobs)==1
    copies=copy_map(a.raw or PROJECT/"work/bf16-b1-recompute-gap/request/raw"/jobs.pop())
    syms={r["symbol_id"]:r["symbol"] for r in csv_rows(req/"symbols.csv")}
    ideal={(r["model"],int(r["H"]),r["phase"]):r for r in csv_rows(out/"operations.csv")
           if r["layer"]=="0"}
    model_cases={(r["model"],int(r["H"])):r for r in csv_rows(out/"cases.csv")}
    hardware={r["model"]:r for r in csv_rows(req/"hardware.csv")}
    bounds=[]
    for (m,h),r in sums.items():
        c=model_cases[m,h]; device=hardware[m]
        observed=float(r["native_nsight_median_layer_us"]); ideal_us=float(c["attention_layer_sol_us"])
        floor=float(c["owner_compute_floor_us"]); max_floor=float(c["owner_compute_floor_max_clock_us"])
        assert device["smCount"]=="132" and int(device["clockRate"])==1980000000 and floor>=ideal_us
        bounds.append(dict(model=m,B=1,H=h,C=1024,kernel_us=observed,ideal_us=ideal_us,
                           max_owner_reference_us=floor,max_owner_ceiling_clock_us=max_floor,
                           reference_geometry_share_of_kernel_gap_pct=100*(floor-ideal_us)/(observed-ideal_us),
                           ceiling_clock_geometry_share_of_kernel_gap_pct=100*(max_floor-ideal_us)/(observed-ideal_us),
                           kernel_us_above_reference_floor=observed-floor))
    write(out/"native-attention-bound.csv",bounds)
    native=defaultdict(list)
    for r in csv_rows(req/"kernels.csv.gz"):
        k=r["model"],int(r["H"])
        if r["replay"]==sums[k]["replay"] and r["phase"] in ("pre_attention_projection","post_attention_projection"):
            native[k,r["phase"]].append(r)
    launches=[]; by_case=[]; by_phase=[]; model_report=[]
    for (m,h),r in sorted(sums.items(),key=lambda z:("SM".index(z[0][0]),z[0][1])):
        nl,hd=(3,512) if m=="S" else (8,1024)
        for ph in ("pre_attention_projection","post_attention_projection"):
            timed=native[(m,h),ph]; op=ideal[m,h,ph]
            idn=dict(model=m,B=1,H=h,C=1024,phase=ph,replay=r["replay"],job=r["job"])
            by_symbol=defaultdict(list); totals=defaultdict(float)
            for t in timed:
                tag=categorize(syms[t["symbol_id"]])
                duration=float(t["duration_us"]);totals[tag]+=duration
                copy=copies[m,t["node"]] if tag=="copy" else ("","")
                by_symbol[t["symbol_id"],tag,t["grid"],t["block"],copy].append(t)
            for (sid,tag,grid,block,copy),ts in by_symbol.items():
                n=len(ts); duration=sum(float(rr["duration_us"]) for rr in ts)
                launches.append(dict(**idn,symbol_id=sid,operation=tag,short=ts[0]["short"],full_name=syms[sid],
                                     grid=grid,block=block,grid_ctas=math.prod(map(int,grid.split("x"))) if grid else "",
                                     copy_bytes=copy[0],copy_direction=copy[1],launches=n,sum_us=duration,per_launch_us=duration/n))
            assert sum(len(ts) for (_,tag,*_),ts in by_symbol.items() if tag=="gemm")==nl
            mrows=h+1024; ncols=hd*4 if ph=="pre_attention_projection" else hd
            assert int(op["useful_tensor_FLOPs"])==2*mrows*ncols*hd
            measured=sum(totals.values()); sol=float(op["duration_us"])*nl
            fields=("normalization","gemm","silu","gate_multiply","copy","bias_add","initialization","other")
            by_phase.append(dict(**idn,layers=nl,M=mrows,N=ncols,K=hd,kernels=len(timed),native_sum_us=measured,
                             modeled_bundle_us=sol,excess_us=measured-sol,gemm_TFLOPs=int(op["useful_tensor_FLOPs"])/(totals["gemm"]/nl)*1e-6,
                             nominal_gemm_peak_us=float(op["tensor_us"])*nl,
                             **{k+"_us":totals[k] for k in fields}))
        inp,output=by_phase[-2:]; add=lambda f:inp[f]+output[f]
        by_case.append(dict(model=m,B=1,H=h,C=1024,pre_native_us=inp["native_sum_us"],pre_sol_us=inp["modeled_bundle_us"],
                            post_native_us=output["native_sum_us"],post_sol_us=output["modeled_bundle_us"],
                            projected_sum_us=add("native_sum_us"),projection_sol_us=add("modeled_bundle_us"),excess_us=add("excess_us"),
                            native_gemm_us=add("gemm_us"),native_non_gemm_us=add("native_sum_us")-add("gemm_us"),
                            native_non_gemm_fraction_pct=100*(1-add("gemm_us")/add("native_sum_us"))))
        if h==1024:
            for rr in (inp,output):
                model_report.append([m,rr["phase"].split("_")[0],f"{rr['M']} × {rr['N']} × {rr['K']}",
                    f"{rr['native_sum_us']/nl:.2f} / {rr['modeled_bundle_us']/nl:.2f}",
                    *[f"{rr[t]/nl:.2f}" for t in ("gemm_us","normalization_us","silu_us","gate_multiply_us","copy_us","bias_add_us")],
                    f"{(rr['initialization_us']+rr['other_us'])/nl:.2f}"])
    assert len(by_case)==6 and len(by_phase)==12
    write(out/"projections.csv",by_case); write(out/"projection-phases.csv",by_phase);write(out/"projection-launches.csv",launches)
    summ=[]
    for r in by_case:
        rate=lambda field:f"{r[field]:.1f}"
        summ.append([f"{r['model']} / {r['H']:,}",rate("pre_native_us")+" / "+rate("pre_sol_us"),rate("post_native_us")+" / "+rate("post_sol_us"),
                     rate("excess_us"),rate("native_gemm_us"),rate("native_non_gemm_us")])
    guide=["# Full-recompute projection time", "The stock BF16 graph computes both projections for all history and candidate rows. Input projection normalizes each token, applies a bias GEMM, then applies SiLU in place. Output projection normalizes attention, gates it with U, applies the residual projection GEMM and adds bias. The source recipe identifies these operators and the associated Nsight node names verify the actual lowering. The model prices each group as a single operation using the maximum of its full-device resource demands. [HSTU projection functions]("+str(PROJECT/"work/dense-waits-20261210/source/hstu_poc/model.py")+":153)",
        "## GPU active time per request, µs",md_table(["Model / H","Pre measured / SoL","Post measured / SoL","Combined excess","GEMM nodes","Other nodes in both groups"],summ),
        "The measured values sum GPU node durations in one actual graph replay nearest the median profiled host time for each case. The excess compares those active durations to the two model groups. The GEMM and other-node columns partition actual GPU time. Allocating the whole non-GEMM column as an independent loss would double-count the normalization, activation and output traffic already present in the grouped SoL. Independent stock plain host replay means determine the reported end-to-end gaps. [All twelve projection groups](projection-phases.csv) · [Native node names, geometry and copy sizes](projection-launches.csv)",
        "## H1,024 measured time per layer, µs",md_table(["Model","Stage","M × N × K","Group measured / SoL","GEMM","Norm","SiLU","Multiply","Copy","Bias add","Other"],model_report),
        "M denotes the GEMM row dimension in the shape column. A CUPTI copy record reports device memory space and bytes transferred by the graph node. It does not resolve whether an operand hit L2 or reached HBM. Other includes any observed initialization or remaining graph node inside the group's boundaries."]
    (out/"projections.md").write_text("\n\n".join(guide)+"\n")


if __name__=="__main__":main()
