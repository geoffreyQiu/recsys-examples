"""Plot one selected serving capacity at each supported p99 target."""
import csv
import argparse
from collections import Counter
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import plotly.graph_objects as go

parser = argparse.ArgumentParser()
parser.add_argument("--directory",type=Path,default=Path(__file__).resolve().parents[2] / "results/serving")
OUT = parser.parse_args().directory
MODELS = ("S", "M", "L")
# Preserve the history colors used for the original capacity plot.
SERIES = (
    (1024, "#2671a5", "o", "circle"),
    (2048, "#c54135", "P", "cross"),
    (4096, "#bc6810", "s", "square"),
    (8192, "#208066", "^", "triangle-up"),
    (16384, "#af477a", "D", "diamond"),
    (32768, "#6254a0", "v", "triangle-down"),
)
INK = "#233744"
with (OUT / "capacity_by_target.csv").open() as f:
    raw = [r for r in csv.DictReader(f) if r["mode"] == "t4s"]
present = {int(r["tokens"]) for r in raw}
SERIES = tuple(series for series in SERIES if series[0] in present)
targets = sorted({float(r["p99_target_ms"]) for r in raw})
dense = "plot_point" in raw[0]
ticks = ([.25,.5,.75,1,1.5,2,3,4,5,7.5,10,15,20,30,50,75,100,150,200,300,500,750,1000,1500,2000]
         if dense else targets)
cases = {(m, n): [] for m in MODELS for n, *_ in SERIES}
seen = set()
for r in raw:
    model, n, target = r["model"], int(r["tokens"]), float(r["p99_target_ms"])
    key = (model, n, target)
    assert key not in seen
    seen.add(key)
    if r["status"] == "supported":
        assert float(r["stable_req_s"]) > 0 and int(r["passing_runs"]) >= 3
        cases[model, n].append(r)
    else:
        assert r["status"] == "no qualifying measured rate" and not r["stable_req_s"]
assert len(seen) == len(cases) * len(targets)
for rs in cases.values():
    rs.sort(key=lambda r: float(r["p99_target_ms"]))
    assert all(float(a["stable_req_s"]) <= float(b["stable_req_s"]) for a, b in zip(rs, rs[1:]))


def coordinates(rs):
    return [float(r["p99_target_ms"]) for r in rs], [float(r["stable_req_s"]) for r in rs]


def draw_static():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": "#42535d", "ytick.color": "#42535d",
                         "axes.edgecolor": "#8ca0a6", "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 1, figsize=(12.8, 9.4), sharex=True)
    fig.subplots_adjust(left=.114, right=.973, bottom=.112, top=.819, hspace=.40)
    fig.text(.114,.955,"Stable serving throughput at each p99 latency budget",size=21,weight="bold")
    fig.text(.114,.918,"Remote KV over InfiniBand   ·   Per-tile CPU verbs   ·   B=1 sender, server-side auto-batching",
             size=11,color="#4d626b")
    handles = [Line2D([],[],ls="none",marker=s,ms=6.5,mfc=c,mec=c,label=f"{n:,}") for n,c,s,_ in SERIES]
    fig.legend(handles=handles,title=None,loc="upper left",bbox_to_anchor=(.222,.897),frameon=False,
               ncol=len(SERIES),columnspacing=1.35,handletextpad=.35,borderaxespad=0)
    fig.text(.114,.879,"History tokens",size=10,weight="bold")
    fig.text(.034,.477,"Largest stable throughput (requests/s per GPU)",ha="center",va="center",rotation=90,size=12)
    fig.text(.54,.043,"p99 latency budget (ms)",ha="center",size=12)
    note=("Extra p99 budgets cover the rise through 95% of each case’s measured 2 s capacity. The original budgets continue to 2 s."
          if dense else "Each marker requires at least 3 of 5 stable, error-free repeats. An empty position means no measured rate qualified.")
    fig.text(.114,.013,note,
             size=9,color="#526771")
    rendered = []
    for model, ax in zip(MODELS, axes):
        ax.set_title(f"Model {model}",loc="left",weight="bold",size=12,pad=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(.219, 2265)
        values = []
        for n, color, shape, _ in SERIES:
            rs = cases[model,n]
            if dense:
                rs = [r for r in rs if r["plot_point"]=="True"]
            x,y = coordinates(rs)
            values.extend(y)
            marks = ax.scatter(x,y,s=22 if dense else 31,marker=shape,color=color,edgecolor="white",linewidth=.45,zorder=3)
            rendered.extend((model,n,float(xp),float(yp)) for xp,yp in marks.get_offsets())
        ax.set_ylim(min(values)*.72,max(values)*1.4)
        yticks=[v for v in (.5,1,10,100,1000,10000) if ax.get_ylim()[0] < v < ax.get_ylim()[1]]
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v>=1 else f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:,.0f}" if v>=100 else f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="both",labelsize=9,length=3,pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#d5dfe2",lw=.65)
        ax.grid(axis="x",color="#e2e9eb",lw=.65)
        ax.axvline(100,color="#91a4ad",lw=.8,ls=":",zorder=1.7)
    for lab in axes[-1].get_xticklabels():
        lab.set_rotation(43)
        lab.set_horizontalalignment("right")
        lab.set_rotation_mode("anchor")
    expected = [(m,n,float(r["p99_target_ms"]),float(r["stable_req_s"])) for (m,n),rs in cases.items() for r in rs
                if not dense or r["plot_point"]=="True"]
    assert Counter(rendered) == Counter(expected)
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"serving_capacity_by_p99.{ext}",dpi=185)
    plt.close(fig)


def draw_interactive():
    fig = go.Figure()
    for m in MODELS:
        for n,c,_,shape in SERIES:
            rs = cases[m,n]
            x,y = coordinates(rs)
            fig.add_trace(go.Scatter(
                x=x, y=y, mode="markers", name=f"{n:,} tokens",visible=m==MODELS[0],
                marker=dict(size=9,color=c,symbol=shape),
                customdata=[[int(r["max_inflight"]), int(r["batch_cap"]), int(r["passing_runs"]),int(r["total_runs"])] for r in rs],
                hovertemplate=f"{n:,} tokens · "+"%{y:,.2f} req/s  ·  X=%{customdata[0]}, cap %{customdata[1]}  ·  %{customdata[2]}/%{customdata[3]} qualifying<extra></extra>",
            ))
    buttons=[dict(label=f"Model {m}",method="update",
                  args=[{"visible":[k==m for k in MODELS for _ in SERIES]}]) for m in MODELS]
    fig.update_layout(template="plotly_white", height=610,
                      margin=dict(l=85,r=24,t=130,b=95),
                      title=dict(text="Stable serving throughput at each p99 latency budget",x=.04,y=.965),
                      updatemenus=[dict(buttons=buttons,direction="down",x=0,y=1.19,xanchor="left",yanchor="top",showactive=True)],
                      legend=dict(orientation="h",x=.17,y=1.175,xanchor="left",yanchor="top"),
                      xaxis=dict(title="p99 latency budget (ms)",type="log",range=[-.66,3.37],
                                 tickvals=ticks,ticktext=[f"{v:g}" for v in ticks],tickangle=-45),
                      yaxis=dict(title="Largest stable throughput (requests/s per GPU)",type="log",autorange=True),
                      hovermode="x unified",hoverlabel=dict(font_size=13),font=dict(family="Arial, sans-serif",color=INK))
    assert sum(len(t.x) for t in fig.data)==sum(map(len,cases.values()))
    fig.write_html(OUT/"serving_capacity_by_p99.html",include_plotlyjs=True,
                   config=dict(displaylogo=False,responsive=True))

if __name__ == "__main__":
    draw_static()
    draw_interactive()
    print(f"{sum(map(len,cases.values()))} supported target points")
