"""Map measured owner completion times to query rows without summing concurrent CTA work."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare import CASES, read, write, key


def main(out):
    rows_by=defaultdict(list)
    with gzip.open(out/"attention/cta-sm.csv.gz","rt",newline="") as f:
        for r in csv.DictReader(f):
            rows_by[(r["model"],int(r["H"]),r["layer"],r["rep"],r["query_probe"])].append(r)
    result=[];curves={};owners=[]
    for (m,h,layer,rep,probe),ctas in rows_by.items():
        assert len(ctas)==132
        active=[r for r in ctas if r["query"] not in ("","-1")]
        assert len(active)==4*((h+1024)//128)
        start=min(int(r["entry_ns"]) for r in ctas)
        stop=max(int(r["exit_ns"]) for r in ctas)
        ends=sorted((max(int(r["wg1_math_end_ns"]),int(r["wg2_math_end_ns"]))-start)/1000 for r in active)
        assert ends[0]>0 and ends[-1]<=(stop-start)/1000
        n=len(ends);row=dict(model=m,H=h,layer=int(layer),rep=int(rep),query_probe=probe,
                             owners=n,owner_sms=len(set(r["sm"] for r in active)),
                             all_cta_envelope_us=(stop-start)/1000,first_math_owner_done_us=ends[0],
                             half_math_owners_done_us=ends[n//2-1],last_math_owner_done_us=ends[-1],
                             final_half_completion_spread_us=ends[-1]-ends[n//2-1],
                             epilogue_or_exit_after_last_math_us=(stop-start)/1000-ends[-1])
        result.append(row);curves[m,h,layer,rep,probe]=ends
        for r in active:
            done=(max(int(r["wg1_math_end_ns"]),int(r["wg2_math_end_ns"]))-start)/1000
            owners.append(dict(model=m,H=h,layer=int(layer),rep=int(rep),query_probe=probe,cta=r["cta"],sm=r["sm"],
                               head=r["head"],query_tile=r["query"],query_region="history" if int(r["query"])*128<h else "candidate",
                               math_done_us=done,finish_to_last_owner_us=ends[-1]-done))
    assert {key(r) for r in result}==set(CASES)
    write(out/"owner-completion-replays.csv",result)
    with gzip.open(out/"owner-query-completions.csv.gz","wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=owners[0]);w.writeheader();w.writerows(owners)
    fig,axes=plt.subplots(2,3,figsize=(12,6.0),sharey=True)
    fig.subplots_adjust(hspace=.53,wspace=.18,left=.09,right=.97,top=.80,bottom=.14)
    fig.suptitle("When the math-owning CTAs finish",x=.045,y=.975,ha="left",fontsize=18,fontweight="bold")
    fig.text(.045,.875,"Measured GPU clock · each step is an output CTA finishing its two math warpgroups · all 132 launch slots accounted for.",fontsize=9)
    representative=[]
    for ax,(m,h) in zip(axes.flat,CASES):
        choices=[r for r in result if key(r)==(m,h)]
        # Use the all-CTA census without detailed tile marks if an envelope-only replay exists.
        controls=[r for r in choices if r["query_probe"] in ("-1","","none","envelope")]
        samples=controls or choices
        center=median(r["all_cta_envelope_us"] for r in samples)
        val=min(samples,key=lambda r:abs(r["all_cta_envelope_us"]-center))
        representative.append(val)
        ends=curves[m,h,str(val["layer"]),str(val["rep"]),val["query_probe"]]
        ax.step([0.,*ends,val["all_cta_envelope_us"]],[len(ends),*reversed(range(len(ends))),0],where="post",c="#176781",lw=1.8)
        ax.axhline(132,ls=":",color="#8a969b",lw=1)
        ax.axvspan(val["half_math_owners_done_us"],val["last_math_owner_done_us"],color="#e2c7a7",alpha=.36)
        ax.annotate(f"{len(ends)} output CTAs",(.02,.82),xycoords="axes fraction",size=8,color="#17516a")
        ax.annotate(f"Last half finishes over {val['final_half_completion_spread_us']:.1f} µs",(.02,.69),xycoords="axes fraction",size=8)
        ax.set_title(f"Model {m}   ·   H{h:,}",loc="left",weight="bold",fontsize=11)
        ax.set_ylim(-3,141);ax.set_yticks([0,32,64,96,132])
        if h==512:ax.set_ylabel("Output CTAs yet to finish")
        if m=="M":ax.set_xlabel("From earliest CTA entry (µs)",size=9)
        for sp in ("top","right"):ax.spines[sp].set_visible(False)
        ax.grid(axis="y",alpha=.15)
    write(out/"owner-completion-examples.csv",representative)
    fig.text(.045,.040,"The curve counts assigned outputs whose math is unfinished. The shaded interval measures completion spread; its duration is not a separately recoverable stall.",fontsize=8)
    for ext in ("pdf","png"):fig.savefig(out/f"figures/owner-completion.{ext}",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    main(p.parse_args().root)
