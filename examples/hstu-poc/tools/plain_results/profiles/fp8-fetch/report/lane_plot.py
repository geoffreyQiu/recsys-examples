"""Summarize measured, disjoint time ranges on a single sampled consumer per case."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(out):
    with (out/"attention-lanes-selected.csv").open() as f:rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.5))
    fig.subplots_adjust(top=.75,bottom=.31,left=.09,right=.97,wspace=.18)
    stages=[("K/V stage wait","#dfa137",("KV_stage_wait_us",)),("QK WGMMA","#27708e",("QK_issue_us","QK_wait0_us")),
            ("Mask, SiLU, cast","#7f68a2",("scale_mask_SiLU_cast_us",)),("PV WGMMA","#308e86",("PV_issue_us","PV_wait0_us")),
            ("WG scheduler","#698193",("WG_scheduler_us",)),("Private expansion","#b45576",("private_expand_us",)),
            ("Other / unmarked","#d0d8dd",("unmarked_before_WG_done_us",))]
    for ax,model in zip(axes,"SM"):
        source=[r for r in rows if r["model"]==model]
        height=[0.,0.,0.]
        for name,color,cols in stages:
            dur=[sum(float(r[c]) for c in cols) for r in source]
            ax.barh(range(3),dur,left=height,height=.48,color=color,label=name)
            height=[a+b for a,b in zip(height,dur)]
        ax.set(yticks=range(3),yticklabels=["H512","H1,024","H2,048"])
        ax.invert_yaxis();ax.set_title("Model "+model,loc="left",fontsize=11,fontweight="bold")
        ax.set_xlabel("Time from first CTA entry to sampled math warpgroup finish (µs)",fontsize=8)
        ax.tick_params(axis="y",length=0);ax.set_axisbelow(True);ax.grid(axis="x",alpha=.19)
        for sp in ("top","right","left"):ax.spines[sp].set_visible(False)
    fig.suptitle("Which stages occupy a late-finishing consumer warpgroup?",x=.045,y=.985,ha="left",fontsize=16,fontweight="bold")
    fig.text(.045,.837,"One measured CTA/SM lane per workload · candidate and history tiles · each WGMMA range combines issue and completion wait.",fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.09),ncol=4,frameon=False,fontsize=8)
    fig.text(.045,.05,"GPU timestamp probes lengthen these intervals. Bars group operations by type. The per-case timelines show their chronological order and overlap.",fontsize=8)
    for ext in ("png","pdf"):fig.savefig(out/"figures"/f"consumer-time.{ext}",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("results",type=Path)
    main(p.parse_args().results)
