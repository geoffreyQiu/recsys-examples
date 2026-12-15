"""Compare a measured replay and its modeled timeline using the same workload and units."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


COLORS = {"attention": "#0e7490", "pre_attention_projection": "#75538e",
          "post_attention_projection": "#c397c4", "scatter": "#d29b3a",
          "embedding": "#57966b", "gather": "#a7bb79", "head": "#799765",
          "io": "#96a4b2", "graph_setup": "#939da7", "host": "#d2d7dd",
          "gap": "#f0f1f4"}
LABELS = {"attention":"Fused attention", "pre_attention_projection":"Input projection",
          "post_attention_projection":"Output projection", "scatter":"K/V scatter",
          "embedding":"Embedding / preprocess", "gather":"Gather", "head":"Head",
          "io":"Model I/O", "graph_setup":"Graph setup / other", "host":"Host boundary",
          "gap":"Between GPU kernels"}
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.spines.right":False,
                     "axes.spines.top":False, "figure.facecolor":"white", "pdf.fonttype":42})


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def shape(r):
    return r["model"], int(r["H"])


def category(value):
    if value in COLORS:
        return value
    if "host" in value:
        return "host"
    if "gap" in value:
        return "gap"
    raise ValueError(f"Unmapped phase {value!r}")


def main(root):
    out = root / "figures"
    out.mkdir(exist_ok=True)
    cases = {shape(r):r for r in read(root/"model/cases.csv")}
    shapes = sorted(cases, key=lambda k:("SM".index(k[0]),k[1]))
    measured = {(shape(r),r["arm"]):r for r in read(root/"request/summary.csv")}
    measured_phases = read(root/"request/phases.csv")
    modeled_phases = read(root/"model/operations.csv")
    metrics = []
    additive = []
    for k in shapes:
        s = cases[k]
        p, a = (measured[k,arm] for arm in ("physical","all-ready"))
        rp, ra = (float(r["host_plain_median_us"]) for r in (p,a))
        ms, ma = float(s["sol_us"]),float(s["ready_request_us"])
        ready_excess = ra-ma
        interaction = (rp-ra)-(ms-ma)
        assert abs(ready_excess+interaction-(rp-ms))<1e-6
        metrics.append(dict(model=k[0],H=k[1],published_measured_us=float(s["measured_us"]),
                            published_sol_us=ms,model_all_ready_us=ma,control_live_us=rp,
                            control_all_ready_us=ra,ready_excess_us=ready_excess,
                            live_minus_ready_us=rp-ra,modeled_live_minus_ready_us=ms-ma,
                            difference_in_exposed_delivery_us=interaction,control_gap_us=rp-ms,
                            published_gap_us=float(s["gap_us"])))
        for arm,r,msched in [("physical",p,"wire"),("all-ready",a,"ready")]:
            totals = {}
            bench = {}
            for row in modeled_phases:
                if shape(row)==k and row["schedule"]==msched:
                    c = category(row["phase"])
                    totals[c] = totals.get(c,0.) + float(row["duration_us"])
            for row in measured_phases:
                if shape(row)==k and row["arm"]==arm:
                    c = category(row["phase"])
                    bench[c] = bench.get(c,0.) + float(row["duration_us"])
            for c in COLORS:
                additive.append(dict(model=k[0],H=k[1],arm=arm,phase=c,
                                     measured_trace_us=bench.get(c,0.),ideal_us=totals.get(c,0.),
                                     difference_us=bench.get(c,0.)-totals.get(c,0.)))
            if abs(sum(bench.values())-float(r["profile_host_us"]))>0.1:
                raise ValueError(f"Unclosed timing budget in {k}/{arm}: {sum(bench.values())} {r['profile_host_us']}")
    write(root/"request-control.csv",metrics)
    write(root/"request-ledger.csv",additive)

    with PdfPages(out/"request-breakdown.pdf") as pdf:
        fig, axes=plt.subplots(2,3,figsize=(13.1,6.65))
        fig.subplots_adjust(left=.11,right=.98,bottom=.17,top=.86,hspace=.58,wspace=.16)
        for ax,k in zip(axes.flat,shapes):
            for y,arm,rows,col in [(3,"wire",modeled_phases,"schedule"),(2,"physical",measured_phases,"arm"),
                                   (1,"ready",modeled_phases,"schedule"),(0,"all-ready",measured_phases,"arm")]:
                for row in rows:
                    if shape(row)!=k or row[col]!=arm:
                        continue
                    start=float(row["start_us"]); width=float(row["end_us"])-start
                    ax.barh(y,width,left=start,height=.55,color=COLORS[category(row["phase"])],
                            linewidth=0)
                if arm in ("physical","all-ready"):
                    plain=float(measured[k,arm]["host_plain_median_us"])
                    ax.scatter([plain],[y+.36],marker="v",s=16,color="#242628",zorder=5)
            ax.set_yticks([3,2,1,0],["Live · SoL","Live · traced","Ready · SoL","Ready · traced"] if k[1]==512 else [""]*4)
            ax.tick_params(axis="y",length=0)
            ax.set_title(f"Model {k[0]}   ·   H{k[1]:,}",loc="left",fontweight="bold",fontsize=11)
            ax.set_xlabel("Time from request start (µs)",fontsize=8)
            ax.xaxis.set_major_locator(MaxNLocator(5)); ax.margins(x=.015)
            ax.set_axisbelow(True);ax.grid(axis="x",color="#e3e6e9",lw=.6)
        fig.suptitle("Where request time goes at batch 1",x=.04,ha="left",y=.987,
                     fontsize=19,fontweight="bold")
        fig.text(.04,.923,"1,024 candidates · One median-nearest graph-node trace per arm. Node tracing delays graph start. Triangles mark the separately timed plain request.")
        fig.legend(handles=[Patch(color=v,label=LABELS[k]) for k,v in COLORS.items()]+[Line2D([],[],marker="v",ms=5,ls="",color="#242628",label="Plain median reference")],loc="lower center",
                   bbox_to_anchor=(.5,.012),ncol=6,frameon=False,fontsize=8)
        pdf.savefig(fig);fig.savefig(out/"request-breakdown.png",dpi=170);plt.close(fig)

        fig, axes=plt.subplots(1,2,figsize=(11.1,5.4))
        fig.subplots_adjust(left=.09,right=.96,wspace=.29,top=.76,bottom=.22)
        for ax,m in zip(axes,"SM"):
            rows=[r for r in metrics if r["model"]==m]
            for col,c,ls,mark,label in [("control_live_us","#055772","-","o","Live KV · measured"),
                                       ("control_all_ready_us","#b26531","-","s","Ready KV · measured"),
                                       ("published_sol_us","#055772","--","o","Live KV · modeled"),
                                       ("model_all_ready_us","#b26531","--","s","Ready KV · modeled")]:
                ax.plot(range(3),[r[col] for r in rows],color=c,ls=ls,marker=mark,ms=5,
                        mfc="white" if ls=="--" else c,label=label)
            ax.set_xticks(range(3),["512","1,024","2,048"]);ax.set_xlabel("History tokens")
            ax.set_ylabel("Request latency (µs)");ax.set_ylim(bottom=0);ax.grid(axis="y",alpha=.22)
            ax.set_title("Model "+m,loc="left",fontweight="bold")
        fig.suptitle("How much latency survives when the KV is ready?",x=.05,y=.975,ha="left",fontsize=17,fontweight="bold")
        fig.text(.05,.86,"Measured lines use identical native graphs and matched input banks. The ready control completes physical delivery before the timer.")
        fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,.04))
        pdf.savefig(fig);fig.savefig(out/"ready-control.png",dpi=170);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    main(p.parse_args().root)
