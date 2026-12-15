"""Show why the native B1 query grid cannot reach the whole-chip tensor roof."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main(root):
    with (root/"model/geometry.csv").open() as f:
        rows=list(csv.DictReader(f))
    fig,axs=plt.subplots(2,1,figsize=(10,6.8))
    fig.subplots_adjust(left=.12,right=.95,bottom=.15,top=.82,hspace=.48)
    colors=["#a05c1f","#60759c","#13747c"]
    labels=["Whole-device ready-KV SoL","Longest owner · Tensor-only floor","Measured native attention · ready KV"]
    cols=["ready_roofline_us","longest_owner_tensor_floor_us","ready_kernel_replay_us"]
    marks=["o","D","o"]
    for ax,m in zip(axs,"SM"):
        cases=sorted((r for r in rows if r["model"]==m),key=lambda r:int(r["H"]))
        for i,r in enumerate(cases):
            vals=[float(r[c]) for c in cols]
            ax.plot([vals[0],vals[2]],[i,i],color="#c4ccd2",lw=2,zorder=1)
            for j,(v,c,mk) in enumerate(zip(vals,colors,marks)):
                ax.scatter([v],[i],marker=mk,facecolor="white" if j==0 else c,edgecolor=c,s=48,zorder=2)
                ax.annotate(f"{v:.1f}",(v,i),xytext=(0,8 if j!=1 else -15),textcoords="offset points",
                            color=c,ha="center",fontsize=8)
        ax.set(yticks=[0,1,2],yticklabels=["H512","H1,024","H2,048"],ylim=(2.5,-.48))
        ax.set_xlim(0,115);ax.set_xlabel("Time per attention kernel (µs)",fontsize=9)
        ax.set_title("Model "+m,loc="left",fontweight="bold",fontsize=11)
        ax.grid(axis="x",alpha=.15);ax.tick_params(axis="y",length=0)
        for sp in ["right","top","left"]:ax.spines[sp].set_visible(False)
    fig.suptitle("A batch of one supplies 32 attention output CTAs",x=.055,y=.973,ha="left",fontsize=17,fontweight="bold")
    fig.text(.055,.878,"4 heads × 8 query tiles. Each owner computes its assigned output on one SM. Helpers decode and distribute K/V.\n"
                       "The middle marker times the largest owner’s scheduled QK and PV work at one SM’s peak. Other work can overlap.",fontsize=9)
    fig.legend(handles=[Line2D([],[],marker=mk,color=c,mfc="white" if i==0 else c,linestyle="",label=l)
                        for i,(c,l,mk) in enumerate(zip(colors,labels,marks))],
               loc="lower center",ncol=3,bbox_to_anchor=(.5,.045),frameon=False,fontsize=8)
    fig.text(.055,.035,"Native attention uses the published binary with all KV ready, CUDA Graph replay, and 1,024 candidates. The floor uses the roofline’s 989.4 TFLOP/s chip peak.",fontsize=8)
    for ext in ("pdf","png"):fig.savefig(root/"figures"/f"attention-owner-bound.{ext}",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    main(p.parse_args().root)
