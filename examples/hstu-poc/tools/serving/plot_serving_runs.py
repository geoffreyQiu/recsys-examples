"""Render the per-run view from the collected study CSVs."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter
from plotly.offline import get_plotlyjs

import argparse

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--directory", type=Path, default=HERE.parents[1] / "results/serving")
OUT = parser.parse_args().directory
MODELS = ("S", "M", "L")
LENGTHS = (1024, 4096, 8192, 16384, 32768)
TEAL, ORANGE, INK = "#087e83", "#c35622", "#293d50"
CASES = {f"{model}-{length}": {"runs": [], "curve": []} for length in LENGTHS for model in MODELS}


def load():
    with (OUT / "confirmation_runs.csv").open() as f:
        for row in csv.DictReader(f):
            if row["mode"] != "t4s":
                continue
            run = {key: float(row[key]) for key in ("p99", "achieved", "offered", "frac", "mean_batch")}
            run.update({key: int(row[key]) for key in ("x", "bmax", "seed", "errors", "n")})
            run["stable"] = row["stable"] == "True"
            run["phase"] = row["phase"]
            CASES[f'{row["model"]}-{row["tokens"]}']["runs"].append(run)
    with (OUT / "capacity_breakpoints.csv").open() as f:
        for row in csv.DictReader(f):
            if row["mode"] == "t4s" and float(row["p99_target_ms"]) <= 2000:
                CASES[f'{row["model"]}-{row["tokens"]}']["curve"].append(
                    [float(row["p99_target_ms"]), float(row["stable_req_s"])]
                )
    for case in CASES.values():
        case["runs"].sort(key=lambda r: (r["offered"], r["x"], r["bmax"], r["seed"]))
        case["curve"].sort()
        assert case["runs"] and case["curve"]
        assert all(run["errors"] == 0 for run in case["runs"])


def format_num(value, _=None):
    if value >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"


def static():
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": "#99abb2",
                         "xtick.color": "#465962", "ytick.color": "#465962"})
    fig, axes = plt.subplots(5, 3, figsize=(14, 12))
    fig.subplots_adjust(left=.10, right=.985, top=.868, bottom=.075, hspace=.38, wspace=.18)
    fig.text(.10,.966, "Remote KV serving throughput versus p99 latency", fontsize=23, weight="bold")
    fig.text(.10,.936, "Each marker is one CPU-verbs run with per-tile waits  ·  B=1 sender  ·  256 candidates per request",
             fontsize=12, color="#435d68")
    handles = [
        Line2D([], [], ls="", marker="o", markersize=5.2, mfc=TEAL, mec=TEAL, label="Stable run"),
        Line2D([], [], ls="", marker="o", markersize=5.5, mfc="none", mec=ORANGE, label="Unstable run"),
        Line2D([], [], color=INK, lw=1.1, drawstyle="steps-post", label="Capacity supported by ≥3 of 5 runs")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.095,.923), ncol=3, frameon=False,
               handletextpad=.55, columnspacing=2.1, fontsize=10)
    fig.text(.017,.475,"Achieved throughput (requests/s)",rotation=90,ha="center",va="center",fontsize=12)
    fig.text(.54,.032,"Measured p99 latency per run (ms, log scale)",ha="center",fontsize=12)
    for ri, length in enumerate(LENGTHS):
        for ci, model in enumerate(MODELS):
            ax = axes[ri,ci]
            case = CASES[f"{model}-{length}"]
            runs, curve = case["runs"], case["curve"]
            xmin = min(r["p99"] for r in runs)/1.18
            xmax = max(r["p99"] for r in runs)*1.2
            ymax = max(r["achieved"] for r in runs)*1.10
            xend = min(2000, xmax)
            ax.set(xscale="log",xlim=(xmin,xmax),ylim=(0,ymax))
            ax.grid(axis="y", color="#dae2e4", linewidth=.6)
            ax.set_axisbelow(True)
            ax.tick_params(axis="both",labelsize=8.4,length=3,pad=3)
            ax.tick_params(axis="x",which="minor",length=0)
            candidates = [c*10**i for i in range(-1,5) for c in (1,3)]
            ticks = [v for v in candidates if xmin*1.03 <= v <= xmax/1.03]
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(format_num))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1,2,2.5,5,10], prune="upper"))
            ax.yaxis.set_major_formatter(FuncFormatter(format_num))
            x, y = map(list, zip(*curve))
            ax.step(x+[xend],y+[y[-1]],where="post",color=INK,lw=1.05,zorder=2)
            for stable in (True,False):
                rows = [r for r in runs if r["stable"]==stable]
                ax.scatter([r["p99"] for r in rows], [r["achieved"] for r in rows],
                           s=12 if stable else 16, facecolors=TEAL if stable else "none",
                           edgecolors="none" if stable else ORANGE, linewidths=.75,
                           alpha=.63 if stable else .79, zorder=3 if stable else 4)
            if ri==0:
                ax.set_title(f"Model {model}",fontsize=14,weight="bold",pad=10)
            if ci==0:
                ax.text(-.175,.5,f"{length//1024}k", transform=ax.transAxes,
                        ha="right",va="center",weight="bold",fontsize=13)
    fig.text(.046,.892, "History¹",fontsize=9.2,weight="bold")
    fig.text(.10,.008, "¹ k = 1,024 history tokens. Axes are scaled per panel. Coincident runs overlap at their measured coordinates.",
             fontsize=9,color="#576873")
    fig.savefig(OUT/"serving_runs.png",dpi=180)
    fig.savefig(OUT/"serving_runs.pdf")
    plt.close(fig)


def interactive():
    template = (HERE / "serving_runs_template.html").read_text()
    page = template.replace("__PLOTLY_LIBRARY__",get_plotlyjs()).replace("__STUDY_DATA__",json.dumps(CASES,separators=(",",":")))
    (OUT/"serving_runs.html").write_text(page)


if __name__ == "__main__":
    load()
    static()
    interactive()
    print("Plotted",sum(len(c["runs"]) for c in CASES.values()),"per-tile runs across",len(CASES),"panels")
