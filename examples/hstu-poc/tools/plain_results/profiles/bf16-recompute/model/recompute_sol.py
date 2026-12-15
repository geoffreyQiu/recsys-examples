"""Audit published B1 BF16 timings, native BF16 tiles, and full-request arithmetic / critical path."""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[3]
PROJECT = Path(os.environ.get("HSTU_PROJECT", "/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma"))
followup = ROOT / "work/fp8-followup/roof"
sys.path.insert(0, str(followup if followup.is_dir() else PROJECT / "work/fp8-followup/roof"))
import model as release


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def release_records(raw):
    results=defaultdict(list)
    for f in sorted(raw.glob("final-[0-9].jsonl")):
        for line in f.open():
            r=json.loads(line)
            if r["model"] in ("S","M") and (r["B"],r["H"],r["C"]) in [(1,h,1024) for h in (512,1024,2048)]:
                results[r["model"],r["H"]].append((f,r))
    return results


def native_walk(h, c, bm, bn, heads, dim):
    assert h%bm==c%bm==bm%bn==0
    n=(h+c)//bm
    rows=[]
    for cta in range(n*heads):
        q=(n-1-cta%n)*bm
        top=(q+bm)//bn
        masking_steps=top-q//bn
        nb=top-1; visited=[]
        # Same descending counter as the non-overlap BF16 target+causal mainloop.
        # For full recompute q and k have the same origin (seqlen_offset=0).
        while nb>=0:
            visited.append(nb)
            if q>h and len(visited)==masking_steps:nb=min(nb,h//bn)
            nb-=1
        ht=[t for t in visited if t*bn<h]
        ct=[t for t in visited if t*bn>=h]
        if q>=h:
            assert set(ct)==set(range(q//bn,(q+bm)//bn))
            valid=bm*(h+1)
        else:
            assert not ct
            valid=bm*q+bm*(bm+1)//2
        # Increasing triangular history + full history per candidate + target diagonal.
        pair_count=len(visited)*bm*bn
        rows.append(dict(cta=cta,head=cta//n,q_first=q,q_last=q+bm-1,
                         q_kind="candidate" if q>=h else "history",history_tiles=len(ht),
                         candidate_tiles=len(ct),total_tiles=len(visited),key_tile_ids=" ".join(map(str,visited)),
                         valid_pairs=valid,issued_pairs=pair_count,masked_pairs=pair_count-valid,
                         useful_tensor_FLOPs=4*dim*valid,issued_tensor_FLOPs=4*dim*pair_count))
    return rows


def source_info(case):
    folder=PROJECT/"work/fp8-cluster/build"/("bfreg"+case["producer_cap"])/"objects/128"
    binary,=folder.glob("*.so")
    assert hashlib.sha256(binary.read_bytes()).hexdigest()==case["binary_sha256"]
    headers=folder/"attn/hstu_hopper"
    for filename, markers in {
        "hstu_fwd_kernel.h": ["m_block * kBlockM > actual_seqlen_h","const int actual_seqlen_offset = actual_seqlen_k - actual_seqlen_q;"],
        "tile_scheduler.hpp": ["return {uint32_t(num_sm)};", "m_block = params.num_blocks_m - 1 - m_block;", "return {int(blockIdx.x)};"],
        "mainloop_fwd_sm90_tma_gmma_ws.hpp": ["cutlass::sizeof_bits_v<Element> == 16 ? kHeadDim < 128 : true","if (is_jump && masking_step == n_masking_steps - 1)"],
        "hstu_fwd_launch_template.h": ["params.seqlen_q, Kernel_traits::kBlockM", "DynamicPersistentTileScheduler","Scheduler::get_grid_dim(scheduler_args, params.num_sm)"]}.items():
        content=(headers/filename).read_text()
        if not all(m in content for m in markers):raise ValueError(f"Review changed native source in {headers/filename}")
    return binary


def selected_histories(released):
    return [r for r in read_csv(released) if r["workflow"]=="recompute" and r["B"]=="1" and r["C"]=="1024"
            and r["H"] in ("512","1024","2048") and r["model"] in ("S","M")]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release",type=Path,default=PROJECT/"results/fp8_followup_c1024")
    parser.add_argument("--out",type=Path,default=ROOT/"outputs/bf16-b1-recompute-gap-c1024/model")
    parser.add_argument("--stock-raw",type=Path,default=PROJECT/"work/fp8-followup/data/registers/6864701")
    args=parser.parse_args()
    cases=selected_histories(args.release/"roof/speed-rooflines.csv")
    assert len(cases)==6
    cases.sort(key=lambda r:("SM".index(r["model"]),int(r["H"])))
    records=release_records(args.stock_raw)
    args.out.mkdir(parents=True,exist_ok=True)
    ops=[]; owners=[]; summary=[]; provenance=[]; released_kernels=[]
    operator_phase={"g1":"pre_attention_projection","g2":"post_attention_projection","ac":"attention","gather":"gather"}
    stock_kernels=read_csv(args.release/"recompute-attention-kernels.csv")
    for c in cases:
        m=c["model"];h=int(c["H"]);num_c=1024
        ident=dict(model=m,B=1,H=h,C=num_c)
        layers,hidden,heads,dim=release.sol.CFG[m];bm,bn,_,_=release.sol.geometry(m)
        gpu=release.sol.HW
        sm_peak=gpu["tensor"]/132
        ceiling_sm_peak=4096*1.98e9
        native=source_info(c)
        walks=native_walk(h,num_c,bm,bn,heads,dim)
        for r in walks:
            owners.append(dict(**ident,**r,sm_peak_tensor_floor_us=r["issued_tensor_FLOPs"]/sm_peak*1e6))
        samples=[];scores=set(); blockinfo=records[m,h]; quota=c["producer_cap"]+"/"+c["consumer_cap"]
        assert sorted(r["block"] for _,r in blockinfo)==[0,1,2]
        for f,r in blockinfo:
            result,=[v for v in r["results"] if v["arm"]==quota]; stock,=[v for v in r["results"] if v["arm"]=="stock"]
            assert result["captured_layers"]==list(range(layers)) and result["score_sha256"]==stock["score_sha256"]
            assert result["binary_sha256"]==c["binary_sha256"] and result["score_count"]==8192
            samples.extend(result["host_ms"]);scores.add(result["score_sha256"])
            provenance.append(dict(**ident,arm=quota,block=r["block"],samples=len(result["host_ms"]),
                host_mean_us=1000*fmean(result["host_ms"]),score_sha256=result["score_sha256"],binary_path=str(native),
                binary_sha256=c["binary_sha256"],original_job=r["job"],gpu=r["gpu"],source=str(f)))
        assert len(samples)==int(c["samples"])==144 and len(scores)==1
        assert math.isclose(fmean(samples),float(c["measured_ms"]),rel_tol=1e-12)
        scheduled=release.sol.ops_recompute(m,1,h,num_c)
        q=release.model_row(m,1,h,"recompute",c["producer"])
        for key in ("sol_ms","arithmetic_intensity","sol_TFLOPs","useful_tensor_FLOPs","scheduled_tensor_FLOPs","modeled_HBM_bytes"):
            assert math.isclose(float(q[key]),float(c[key]),rel_tol=1e-12)
        t=0.; totals=defaultdict(float); first_att=None
        def record(name,phase,layer,flops,issued,hbm,sfu,fp32,seconds,bound):
            nonlocal t
            us=seconds*1e6
            ops.append(dict(**ident,layer=layer,phase=phase,op=name,start_us=t,end_us=t+us,duration_us=us,
                resource_bound=bound,useful_tensor_FLOPs=int(flops),scheduled_tensor_FLOPs=int(issued),
                modeled_HBM_bytes=int(hbm),sfu_ops=int(sfu),fp32_instructions=int(fp32),
                tensor_us=issued/gpu["tensor"]*1e6,hbm_us=hbm/gpu["hbm"]*1e6,
                sfu_us=sfu/gpu["sfu"]*1e6,fp32_us=fp32/gpu["fp32"]*1e6))
            totals[phase]+=us;t+=us
        record("input notification","io",-1,0,0,0,0,0,release.sol.LAT["t_in"],"notification")
        for o in scheduled:
            phase=operator_phase.get(o["part"],"embedding" if o["name"]=="embedding" else "head")
            if phase=="attention" and first_att is None:first_att=o
            record(o["name"],phase,o["layer"] if o["layer"] is not None else -1,o["flops"],
                o.get("scheduled_tensor_flops",o["flops"]),o["hbm"],o["sfu"],o["fp32"],o["t"],o["bound"])
        record("output notification","io",-1,0,0,0,0,0,release.sol.LAT["t_out"],"notification")
        assert math.isclose(t,float(c["sol_ms"])*1000,rel_tol=1e-12)
        a=first_att;issued=sum(r["issued_tensor_FLOPs"] for r in walks)
        useful=sum(r["useful_tensor_FLOPs"] for r in walks)
        assert a["scheduled_tensor_flops"]==issued and a["flops"]==useful
        heaviest=max(r["issued_tensor_FLOPs"] for r in walks)
        expected=h*(h+1)//2+num_c*(h+1)
        assert expected*heads==sum(r["valid_pairs"] for r in walks)
        assert max(r["total_tiles"] for r in walks)==(h+bm)//bn
        measured=fmean(samples)*1000
        summary.append(dict(**ident,layers=layers,hidden=hidden,heads=heads,head_dim=dim,
            measured_us=measured,sol_us=t,gap_us=measured-t,measured_TFLOPs=float(c["measured_TFLOPs"]),
            sol_TFLOPs=float(c["sol_TFLOPs"]),HBM_intensity=float(c["arithmetic_intensity"]),
            attention_sol_us=totals["attention"],attention_layer_sol_us=a["t"]*1e6,attention_bound=a["bound"],
            projection_sol_us=totals["pre_attention_projection"]+totals["post_attention_projection"],
            embedding_head_sol_us=totals["embedding"]+totals["gather"]+totals["head"],io_us=totals["io"],
            input_projection_sol_us=totals["pre_attention_projection"],output_projection_sol_us=totals["post_attention_projection"],
            q_tile_rows=bm,kv_tile_rows=bn,owner_ctas=len(walks),launched_ctas=132,
            owner_compute_floor_us=heaviest/sm_peak*1e6,owner_compute_floor_max_clock_us=heaviest/ceiling_sm_peak*1e6,
            balanced_owner_floor_us=issued/len(walks)/sm_peak*1e6,scheduled_attention_GFLOPs=issued/1e9,
            useful_attention_GFLOPs=useful/1e9,attention_HBM_MiB=a["hbm"]/(1024**2),
            valid_pairs_per_head=expected,scheduled_pairs_per_head=issued//(4*heads*dim),
            masked_share_pct=100*(1-useful/issued),issued_peak_tensor_us=issued/gpu["tensor"]*1e6,
            modeled_HBM_us=a["hbm"]/gpu["hbm"]*1e6,modeled_SFU_us=a["sfu"]/gpu["sfu"]*1e6,
            modeled_FP32_us=a["fp32"]/gpu["fp32"]*1e6,
            useful_request_tensor_FLOPs=c["useful_tensor_FLOPs"],scheduled_request_tensor_FLOPs=c["scheduled_tensor_FLOPs"],
            modeled_request_HBM_bytes=c["modeled_HBM_bytes"],producer_cap=c["producer_cap"],consumer_cap=c["consumer_cap"],
            binary_sha256=c["binary_sha256"],score_sha256=scores.pop(),measurement_jobs=c["measurement_jobs"],samples=len(samples)))
        released_kernels.extend(r for r in stock_kernels if r["model"]==m and r["H"]==str(h) and r["B"]=="1" and r["binary_sha256"]==c["binary_sha256"])
    for f,rows in (("cases",summary),("operations",ops),("owner-work",owners),("release-blocks",provenance),
                   ("release-isolated-H1024",released_kernels)):
        write(args.out/(f+".csv"),rows)
    print(f"{len(summary)} cases, {len(ops)} ideal segments, {len(owners)} valid output CTA assignments verified against release data.")


if __name__=="__main__":main()
