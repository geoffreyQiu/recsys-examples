"""Render the BF16 plain-run comparisons from qualified isolated measurements."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch,Rectangle
import numpy as np
from grid_spec import BATCHES,COARSE,RAW,TILE,BASIC
from records import read_model,KV,WIRE

INK="#183644"
COLORS={"fetch":"#81b9d8","wire":"#e7a083","local":"#e6ca82","critical":"#ffe4a9",
        "overhead":"#c4d9a9","mixed":"#dbcae6"}
NAMES={"fetch":"Measured CPU tile fetch wins","wire":"Wire floor exceeds recompute",
       "local":"Local cached forward also loses","critical":"Both peak-delivery controls lose",
       "overhead":"Both peak-delivery controls win","mixed":"Peak-delivery controls disagree"}
TIE=.0046
HIST_LABELS=[f"{h/1024:g}k" for h in COARSE]

def table(file,records):
    with file.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)

def crossing(ratios):
    if ratios[-1]<1:return None,"beyond measured range"
    for i in range(len(COARSE)-2,-1,-1):
        a,b=ratios[i:i+2]
        if a<1<=b:
            f=-math.log(a)/math.log(b/a)
            return COARSE[i]*(COARSE[i+1]/COARSE[i])**f,"bracketed"
    return COARSE[0],"fetch ahead throughout"

def cause(root,r):
    if r["tile_ms"]<=r["recompute_ms"]:return "fetch",{}
    if r["wire_ms"]>r["recompute_ms"]:return "wire",{}
    control={}
    for method in ("deadlines","publisher"):
        p=root/"controls"/method/f"{r['model']}-{r['B']}-{r['H']}.json"
        v=json.loads(p.read_text())
        assert v["C"] == r["C"]
        for mode,x in v["modes"].items():
            control[method+"_"+mode+"_us"]=median(x["gpu_us"])
    def diff(method,mode):
        return control[method+"_"+mode+"_us"]-control[method+"_recompute_us"]
    lost=[diff(method,"peak_wire")>0 for method in ("deadlines","publisher")]
    if all(lost):
        local=all(diff(method,"local")>0 for method in ("deadlines","publisher"))
        return ("local" if local else "critical"),control
    return ("overhead" if not any(lost) else "mixed"),control

def axis(ax):
    ax.set(xticks=range(len(COARSE)),xticklabels=HIST_LABELS,yticks=range(6),yticklabels=BATCHES,
           xlim=(-.5,len(COARSE)-.5),ylim=(-.5,5.5))
    ax.tick_params(length=0,labelsize=8)
    ax.set_xlabel("History tokens per user",fontsize=9)
    for s in ax.spines.values():s.set_visible(False)

def save(fig,out,stem):
    for suffix in ("pdf","png"):fig.savefig(out/(stem+"."+suffix),dpi=180,facecolor="white",bbox_inches="tight",pad_inches=.17)
    plt.close(fig)

def rebuild_raw(root,out,candidates):
    out.mkdir(exist_ok=True,parents=True)
    records=[]; cs=[]; controls=[]; crosses=[]
    for model in "SML":
        d=read_model(root/"data",model,candidates)
        for b in BATCHES:
            ratios=[]
            for h in COARSE:
                vals={mode:d[b,h,mode]["host_mean_ms"] for mode in (BASIC,TILE,RAW,"recompute","local")}
                chosen=min((BASIC,TILE,RAW),key=vals.__getitem__);best=vals[chosen]
                pick=next(mode for mode in (BASIC,TILE,RAW) if vals[mode]<=best*(1+TIE))
                medians={mode:d[b,h,mode]["host_p50_ms"] for mode in (BASIC,TILE,RAW)}
                median_best=min(medians.values())
                median_pick=next(mode for mode,ms in medians.items() if ms<=median_best*(1+TIE))
                r=dict(model=model,B=b,H=h,C=candidates,basic_ms=vals[BASIC],tile_ms=vals[TILE],raw_ms=vals[RAW],
                       recompute_ms=vals["recompute"],local_ms=vals["local"],wire_ms=b*h*KV[model]/WIRE*1000,
                       basic_p50_ms=medians[BASIC],tile_p50_ms=medians[TILE],raw_p50_ms=medians[RAW],
                       displayed_mode_by_median=median_pick,
                       tile_max_ms=max(d[b,h,TILE]["host_samples_ms"]),
                       winning_mode=chosen,displayed_mode=pick,ratio=vals["recompute"]/best,tile_ratio=vals["recompute"]/vals[TILE],
                       displayed_delta_pct=100*(vals[pick]/vals[BASIC]-1),raw_delta_pct=100*(vals[RAW]/vals[BASIC]-1))
                r["cause"],control=cause(root,r)
                if control:controls.append(dict(model=model,B=b,H=h,**control))
                records.append(r);ratios.append(r["ratio"])
                if (b,h,"basic-repeat") in d:
                    cs.append(dict(model=model,B=b,H=h,signed_repeat_pct=100*(d[b,h,"basic-repeat"]["host_mean_ms"]/vals[BASIC]-1)))
            val,kind=crossing(ratios);crosses.append(dict(model=model,measure="latency",B=b,tokens=val,classification=kind))
        ceiling=[]
        for h in COARSE:
            # Section 4.1 uses its measured 49.4 GB/s link rate for the capacity ceiling.
            nic=49.4e9/(h*KV[model])
            local=max(b*1000/d[b,h,"local"]["host_mean_ms"] for b in BATCHES)
            rc=max(b*1000/d[b,h,"recompute"]["host_mean_ms"] for b in BATCHES)
            ceiling.append(min(nic,local)/rc)
        v,k=crossing(ceiling);crosses.append(dict(model=model,measure="capacity ceiling",B="",tokens=v,classification=k))
    table(out/"matrix.csv",records);table(out/"crossings.csv",crosses);table(out/"basic-repeats.csv",cs)
    if controls:table(out/"cause-controls.csv",controls)
    render(out,records,crosses,candidates)


def render(out,records,crosses,candidates):
    def changed_by_median(r):
        if "displayed_mode_by_median" in r:
            return r["displayed_mode"] != r["displayed_mode_by_median"]
        return (r["model"],r["B"],r["H"]) == ("S",16,4096)

    data={(r["model"],r["B"],r["H"]):r for r in records}
    fig,axs=plt.subplots(1,3,figsize=(17,4.4))
    fig.subplots_adjust(top=.76,bottom=.22,left=.043,right=.966,wspace=.12)
    norm=TwoSlopeNorm(0,-1,1); cmap=LinearSegmentedColormap.from_list("ratio",["#b74343","#f8f4ee","#3984ae"])
    for model,ax in zip("SML",axs):
        vals=[[math.log2(data[model,b,h]["ratio"]) for h in COARSE] for b in BATCHES]
        im=ax.pcolormesh(np.arange(13)-.5,np.arange(7)-.5,vals,cmap=cmap,norm=norm,edgecolor="white",lw=.9)
        axis(ax);ax.set_title(f"Model {model}",loc="left",fontsize=12,color=INK)
        pts=np.full(len(BATCHES),np.nan)
        for r in [r for r in crosses if r["model"]==model]:
            if r["tokens"] is None:continue
            x=np.interp(math.log(r["tokens"]),np.log(COARSE),range(12))
            if r["measure"]=="latency":
                i=BATCHES.index(r["B"])
                if r["classification"]=="bracketed": pts[i]=x
                else:ax.plot(-.35,i,marker="<",color=INK,ms=4)
            else:
                if r["classification"]=="bracketed":ax.axvline(x,color=INK,ls="--",lw=1)
        ax.plot(pts,range(len(BATCHES)),'-o',lw=1.25,ms=4,color=INK)
    axs[0].set_ylabel("Batch size")
    fig.text(.042,.946,f"Break-even for remote KV fetch · {candidates:,} candidates per user",weight="bold",fontsize=17,color=INK)
    fig.text(.043,.867,"Blue favors the fastest of three measured fetch paths. Dots mark upper latency crossings. Left triangles mean fetch wins all 12 histories. Dashed lines mark capacity crossings.",fontsize=10)
    cb=fig.colorbar(im,ax=axs.tolist(),location="bottom",fraction=.065,pad=.23,aspect=50)
    cb.set_ticks([-1,-.5,0,.5,1],labels=["Recompute 2× faster","1.4×","Equal","1.4×","Fetch 2× faster"])
    save(fig,out,f"c{candidates}-breakeven")
    fig,axs=plt.subplots(1,3,figsize=(18,4.5));fig.subplots_adjust(top=.75,bottom=.25,left=.048,right=.99,wspace=.11)
    for model,ax in zip("SML",axs):
        for i,b in enumerate(BATCHES):
            for j,h in enumerate(COARSE):
                r=data[model,b,h]
                ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=COLORS[r["cause"]],edgecolor="white",lw=.8))
                ax.text(j,i,f"{r['tile_ratio']:.2f}",ha="center",va="center",fontsize=7.4,color=INK)
        axis(ax);ax.set_title(f"Model {model}",loc="left",fontsize=12)
    axs[0].set_ylabel("Batch size")
    fig.text(.048,.942,f"Why CPU-verbs per-tile fetch wins or loses · {candidates:,} candidates per user",fontsize=16,weight="bold",color=INK)
    fig.text(.048,.860,"Each cell gives full recompute time divided by no-relay CPU tile fetch time. The payload floor uses 49.685 GB/s. Peak-delivery controls retain the candidate forward.",fontsize=10)
    fig.legend(handles=[Patch(facecolor=v,label=NAMES[k]) for k,v in COLORS.items() if any(r["cause"]==k for r in records)],
               loc="lower center",bbox_to_anchor=(.5,.008),ncol=3,fontsize=9,frameon=False)
    save(fig,out,f"c{candidates}-causes")
    fig,axs=plt.subplots(3,2,figsize=(17,11));fig.subplots_adjust(top=.88,bottom=.067,left=.058,right=.987,hspace=.45,wspace=.12)
    bound=max(abs(r[k]) for r in records for k in ("displayed_delta_pct","raw_delta_pct"))
    scale=TwoSlopeNorm(0,-max(bound,1),max(bound,1))
    color=LinearSegmentedColormap.from_list("impl",["#4d98b6","#f6f4ef","#d58768"])
    for i,model in enumerate("SML"):
        for col in (0,1):
            ax=axs[i,col]
            for y,b in enumerate(BATCHES):
                for x,h in enumerate(COARSE):
                    r=data[model,b,h];delta=r["raw_delta_pct" if col else "displayed_delta_pct"]
                    mode=RAW if col else r["displayed_mode"]
                    label=("≈ basic" if col==0 and mode==BASIC else ("verbs tile" if mode==TILE else "raw tile"))
                    if col==0 and changed_by_median(r):label+="†"
                    ax.add_patch(Rectangle((x-.5,y-.5),1,1,facecolor=color(scale(delta)),edgecolor="white",lw=.9))
                    ax.text(x,y,label+"\n"+f"{delta:+.1f}%",ha="center",va="center",fontsize=7.3,color=INK)
            axis(ax);ax.set_title(f"Model {model}  ·  "+("Raw GPU per-tile vs basic verbs" if col else "Fastest among the three fetch implementations"),fontsize=11,loc="left")
            if col==0:ax.set_ylabel("Batch size")
    fig.text(.057,.963,f"Fastest implementation relative to basic CPU verbs · {candidates:,} candidates per user",fontsize=18,weight="bold",color=INK)
    fig.text(.058,.928,"Negative values mean lower end-to-end latency. Within 0.46% of the best mean, the left column prefers basic verbs, then no-relay verbs tile. Raw tile uses prelaunch and exclusive QPs.",fontsize=9.4)
    if any(changed_by_median(r) for r in records):
        fig.text(.058,.018,"† Applying the same tie rule to median latency changes the selection. Cells show mean end-to-end latency.",fontsize=9,color=INK)
    save(fig,out,f"c{candidates}-fastest")
    return

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=int, choices=(1024, 2048))
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rebuild_raw(args.campaign, args.output, args.candidates)
