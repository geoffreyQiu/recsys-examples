"""Account for non-overlapping operations on one measured math warpgroup; retain distance to global tail."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import median


def phases(name):
    if name in ("consumer_wait_K","consumer_wait_V"): return "KV_stage_wait"
    if name=="consumer_QK_scheduler": return "WG_scheduler"
    if name=="consumer_scale_mask_silu_cast": return "scale_mask_SiLU_cast"
    if name.startswith("consumer_QK_"): return "QK_"+name.rsplit("_",1)[1]
    if name.startswith("consumer_PV_"): return "PV_"+name.rsplit("_",1)[1]
    if name.startswith("private_expand_"):return "private_expand"
    raise ValueError(f"Unknown consumer phase {name}")


def read(path):
    with gzip.open(path,"rt",newline="") as f:
        yield from csv.DictReader(f)


def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main(out):
    keys=("model","H","rep","layer")
    env=defaultdict(list)
    for m in read(out/"attention/cta-sm-envelope.csv.gz"):
        if m["probed_cluster"]=="15": continue
        env[tuple(m[c] for c in keys)].append(m)
    lane_events=defaultdict(list)
    for e in read(out/"attention/attention-range-events.csv.gz"):
        if e["actor"].startswith("math warpgroup"):
            key=(*[e[c] for c in keys],e["cta"],e["role"])
            lane_events[key].append(e)
    rows=[]
    for (m,h,rep,layer),ctas in env.items():
        lo=min(int(r["start_ns"]) for r in ctas)
        hi=max(int(r["end_ns"]) for r in ctas)
        owner_finishes=[(int(c["wg"+role+"_done_ns"]), c, role) for c in ctas if c["owner"]=="1" for role in ("1","2")]
        tail=max(t for t,_,_ in owner_finishes)
        end,owner,role=max((x for x in owner_finishes if x[1]["cluster"]==x[1]["probed_cluster"]),key=lambda x:x[0])
        ranges=sorted(lane_events[m,h,rep,layer,owner["cta"],role],key=lambda r:int(r["start_ns"]))
        prior=lo; totals=defaultdict(float); hist_qk=0;cand_qk=0
        for r in ranges:
            start,finish=int(r["start_ns"]),int(r["end_ns"])
            if start<prior or finish<start or finish>end:
                raise ValueError(("Ranges on same warpgroup overlap",m,h,rep,layer,owner["cta"],role,r["op"],start,prior,finish,end))
            name=phases(r["op"])
            totals[name]+=(finish-start)/1000; prior=finish
            if name=="QK_issue":
                hist_qk+=r["region"]=="history";cand_qk+=r["region"]=="candidate"
        row=dict(model=m,H=int(h),rep=int(rep),layer=int(layer),cluster=int(owner["cluster"]),
                 cta=int(owner["cta"]),sm=int(owner["sm"]),wg=int(role),
                 all_CTA_envelope_us=(hi-lo)/1000,from_first_CTA_to_wg_done_us=(end-lo)/1000,
                 sampled_wg_before_last_owner_us=(tail-end)/1000,
                 sampled_wg_to_kernel_exit_us=(hi-end)/1000,
                 history_QK_tiles=hist_qk,candidate_QK_tiles=cand_qk)
        for col in ("KV_stage_wait","WG_scheduler","QK_issue","QK_wait0","scale_mask_SiLU_cast","PV_issue","PV_wait0","private_expand"):
            row[col+"_us"]=totals[col]
        row["unmarked_before_WG_done_us"]=(end-lo)/1000-sum(totals.values())
        assert row["unmarked_before_WG_done_us"]>=-1e-6
        rows.append(row)
    write(out/"attention-lanes-all.csv",rows)
    chosen=[]
    for m in "SM":
        for h in (512,1024,2048):
            part=[r for r in rows if (r["model"],r["H"])==(m,h)]
            typical=median(r["all_CTA_envelope_us"] for r in part)
            # Prefer a sampled lane finishing within 0.5 µs of the last math WG, then choose a typical kernel.
            late=min(r["sampled_wg_before_last_owner_us"] for r in part)
            eligible=[r for r in part if r["sampled_wg_before_last_owner_us"]<=late+0.5]
            chosen.append(min(eligible,key=lambda r:abs(r["all_CTA_envelope_us"]-typical)))
    write(out/"attention-lanes-selected.csv",chosen)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    main(p.parse_args().results)
