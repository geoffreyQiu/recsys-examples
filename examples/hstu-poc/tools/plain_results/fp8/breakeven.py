"""Plot measured dense release break-even matrices for CPU per-tile and the fastest of three transports."""
import argparse
import csv
import math
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator
import numpy as np

from tables import read_csv
from fastest import FIELD, measurements
from shapes import BATCHES, HISTORIES, MODELS, TILE

SHAPES = tuple(product(MODELS,BATCHES,HISTORIES))


def shape(row):
    return row["model"], int(row["B"]), int(row["H"])


def load_matrices(directory, transport_directory=None):
    verified = measurements(directory,transport_directory)
    matched = {shape(r):float(r["bf16_selected_ms"]) for r in read_csv(directory/"paired-comparison.csv")}
    if set(matched)!=set(SHAPES):
        raise ValueError("Missing primary matched BF16 control")
    controls = {}
    for row in read_csv(directory/"recompute-final-controls.csv"):
        if row["producer"]=="stock":
            continue
        key=(*shape(row),int(row["producer_cap"]),int(row["consumer_cap"]))
        ms=float(row["host_mean_ms"])
        if (key in controls or not 0<ms<math.inf or row["producer"]!="native BF16"
                or int(row["blocks"])!=3 or int(row["n"])<=0 or int(row["C"])!=1024
                or len(row["binary_sha256"])!=64 or not row["job"]):
            raise ValueError(f"Invalid physical full-recompute control at {key}")
        controls[key]=row

    cpu,fastest={},{}
    for r in verified:
        m,b,h=shape(r)
        for data,mode in [(cpu,TILE),(fastest,r["strict_fastest"])]:
            prefix=FIELD[mode]
            p,c=r[prefix+"_producer_reg"],r[prefix+"_math_reg"]
            reference=controls[m,b,h,p,c]
            recompute=float(reference["host_mean_ms"])
            if mode==TILE and recompute!=matched[m,b,h]:
                raise ValueError(f"BF16 control mismatch at {m,b,h}")
            fetch=r[prefix+"_ms"]
            data[m,b,h]=dict(model=m,B=b,H=h,fetch_mode=mode,producer_reg=p,math_reg=c,
                             fetch_ms=fetch,recompute_ms=recompute,speedup=recompute/fetch,
                             fetch_job=r[prefix+"_job"],recompute_job=reference["job"],
                             fetch_binary_sha256=r[prefix+"_binary_sha256"],
                             recompute_binary_sha256=reference["binary_sha256"])
    return cpu,fastest


# Symmetric direction about 1×; colors change more rapidly around equality.
LEVELS = [.80,.90,.98,1,1.02,1.15,1.5,2.5,4.0]
COLORS = ["#a93a37","#d98477","#f8ded5","#faf9f6","#e4f1f4","#b1d9e1","#73b4c8","#318099","#155571"]
POSITIONS=np.log2(LEVELS)
NORM=Normalize(POSITIONS[0],POSITIONS[-1],clip=True)
CMAP=LinearSegmentedColormap.from_list("break_even",list(zip(NORM(POSITIONS),COLORS)),N=2048)


def draw(rows, best_of_three):
    if set(rows)!=set(SHAPES):
        raise ValueError("Break-even matrix requires a complete measured 3×6×25 grid")
    fig,axes=plt.subplots(3,1,figsize=(16.6,10.0),sharex=True)
    fig.subplots_adjust(left=.064,right=.986,bottom=.177,top=.863,hspace=.32)
    title=("Fastest measured FP8 fetch across three transports" if best_of_three else
           "FP8 fetch with CPU verbs and per-tile waits")
    subtitle=("Basic CPU verbs, CPU per-tile with no relay, raw GDAKI per-tile" if best_of_three else
              "CPU verbs per-tile with no GPU relay")
    fig.text(.044,.965,title,va="top",fontsize=20,weight="semibold",color="#172b38")
    fig.text(.045,.908,subtitle+"   ·   1,024 candidates per user   ·   end-to-end host latency",fontsize=11,color="#3e5360")
    img=None
    for ax,m in zip(axes,MODELS):
        values=np.array([[rows[m,b,h]["speedup"] for h in HISTORIES] for b in BATCHES])
        if not np.all(np.isfinite(values)&(values>0)):
            raise ValueError(f"Missing or invalid measured ratio at model {m}")
        img=ax.imshow(np.log2(values),norm=NORM,cmap=CMAP,aspect="auto",interpolation="nearest",origin="lower")
        ax.set_title(f"Model {m}   ·   {np.sum(values>1)}/{values.size} fetch wins",fontsize=11.5,
                     loc="left",color="#253e4b",pad=5)
        for i,b in enumerate(BATCHES):
            for j,h in enumerate(HISTORIES):
                v=values[i,j]
                label=f"{v:.3f}" if abs(v-1)<.01 else f"{v:.2f}"
                color="white" if v>=2.05 or v<.85 else "#152e3b"
                ax.text(j,i,label,ha="center",va="center",fontsize=8.8,color=color)
            wins=np.flatnonzero(values[i,:]>1)
            if wins.size:
                ax.add_patch(Rectangle((wins[0]-.49,i-.485),.98,.97,linewidth=1.4,
                                       fill=False,edgecolor="#274a5a"))
        ax.set_xticks(range(len(HISTORIES)),labels=[f"{h:,}" for h in HISTORIES])
        ax.set_yticks(range(len(BATCHES)),labels=[str(b) for b in BATCHES])
        ax.xaxis.set_minor_locator(FixedLocator(np.arange(len(HISTORIES)+1)-.5))
        ax.yaxis.set_minor_locator(FixedLocator(np.arange(len(BATCHES)+1)-.5))
        ax.grid(which="minor",color="white",lw=.9)
        ax.tick_params(axis="both",which="both",length=0,labelsize=9,pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_ylabel("Batch size",fontsize=10)
    axes[-1].set_xlabel("History tokens per user",fontsize=10)
    cbax=fig.add_axes([.335,.075,.33,.013])
    cb=fig.colorbar(img,cax=cbax,orientation="horizontal")
    ticks=[.8,1,1.5,2,3,4]
    cb.set_ticks(np.log2(ticks),labels=[f"{t:g}×" for t in ticks]);cb.outline.set_visible(False)
    cb.ax.tick_params(length=2,labelsize=8.5)
    fig.text(.5,.021,"Matched BF16 recompute time ÷ FP8 fetch time.    Red below 1 favors recompute. "
             "Blue above 1 favors fetch.    Outlines mark the first measured fetch win per batch.",
             ha="center",fontsize=9.2,color="#314a57")
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release",type=Path)
    parser.add_argument("--out",type=Path,help="Destination for regenerated tables and figures")
    parser.add_argument("--transport-directory",type=Path,help="Complete held-out transport tables and archive index")
    args=parser.parse_args()
    cpu,fastest=load_matrices(args.release,args.transport_directory)
    out=args.out or args.release/"breakeven"
    out.mkdir(parents=True,exist_ok=True)
    fields=["comparison",*next(iter(cpu.values()))]
    with TemporaryDirectory(dir=out) as staging:
        staging=Path(staging)
        with PdfPages(staging/"breakeven-matrices.pdf") as pdf,(staging/"breakeven-matrices.csv").open("w",newline="") as dst:
            writer=csv.DictWriter(dst,fieldnames=fields)
            writer.writeheader()
            for name,rows,fast in [("cpu-tile",cpu,False),("fastest-of-three",fastest,True)]:
                fig=draw(rows,fast)
                fig.savefig(staging/f"{name}.png",dpi=155,facecolor="white")
                pdf.savefig(fig);plt.close(fig)
                for row in rows.values():
                    writer.writerow(dict(comparison=name,**row))
        for file in staging.iterdir():
            file.replace(out/file.name)


if __name__=="__main__":
    main()
