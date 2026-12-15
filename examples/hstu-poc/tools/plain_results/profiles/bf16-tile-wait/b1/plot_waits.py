"""Draw measured producer and consumer waits for the first B1/4K replay of each policy."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from readiness import draw_publications, publication_rows, tile_label
from analyze_waits import intersection


ARMS = ("layer", "tile")
TITLE = {"layer": "Whole-layer wait", "tile": "Per-tile wait"}
INK, MUTED, GRID = "#183440", "#506570", "#d9e1e4"
PRODUCER, K_STAGE, V_STAGE = "#b04c13", "#3a5c94", "#008376"
MATH, PUBLICATION, OVERLAP = "#788a96", "#6c4976", "#875519"


def work_id(cta):
    return cta["user"], cta["head"], cta["query_block"]


def observed(record, start, stop, offset):
    a, b = record[start], record[stop]
    if (a is None) != (b is None) or (a is not None and a > b):
        raise ValueError(f"Incomplete or reversed interval {start} / {stop}")
    return None if a is None else ((a-offset)/1000, (b-offset)/1000)


def gathered(cta, offset, num_tiles, final_publication):
    groups = sorted(cta["warpgroups"], key=lambda g: g["warpgroup"])
    if [g["warpgroup"] for g in groups] != [0, 1]:
        raise ValueError("Expected two observed consumer warpgroups")
    if any((g["sm"], g["block"]) != (cta["producer"]["sm"], cta["producer"]["block"]) for g in groups):
        raise ValueError("Producer and consumer physical identities differ")
    producers, producer_tiles = [], {}
    for check in cta["producer_checks"]:
        wait = observed(check, "rdma_wait_begin_ns", "rdma_wait_end_ns", offset)
        if wait is not None:
            producers.append(wait)
            producer_tiles[check["n_block"]] = wait
    consumers = []
    for g in groups:
        waits = {"k": [], "v": [], "math": [], "overlap": []}
        for t in g["tiles"]:
            for phase in ("k", "v"):
                pair = observed(t, f"{phase}_wait_begin_ns", f"{phase}_wait_end_ns", offset)
                if pair is not None:
                    waits[phase].append(pair)
            if t["n_block"] < num_tiles:
                for phase in ("qk", "pv"):
                    interval = observed(t, f"{phase}_begin_ns", f"{phase}_end_ns", offset)
                    waits["math"].append(interval)
                    later = [(a,min(b,final_publication)) for n,(a,b) in producer_tiles.items()
                             if n < t["n_block"] and a < final_publication]
                    waits["overlap"].extend(intersection([interval], later))
        consumers.append(waits)
    return dict(p=producers, c=consumers, sm=cta["producer"]["sm"], block=cta["producer"]["block"])


def read_data(run):
    data, control = {}, {}
    records, replays, events = {}, {}, {}
    for arm in ARMS:
        path = run/f"physical-{arm}-1.json"
        record = json.loads(path.read_text())
        replay = record["trace"][0]
        offset = replay["dispatch"][0]
        publications = {s: (t-offset)/1000 for l,s,t in replay["cpu"]["ev"] if l == 0}
        records[arm] = {k: record[k] for k in ("geometry", "history", "slurm_job", "model")}
        replays[arm] = {"dispatch": replay["dispatch"]}
        events[arm] = [(s,t) for l,s,t in replay["cpu"]["ev"] if l == 0]
        if not publications or max(publications) != 32 or list(publications) != sorted(publications):
            raise ValueError(f"Expected monotonically increasing progress ending at chunk 32 in {path}")
        geo=record["geometry"]
        ctas = {work_id(c): gathered(c, offset, record["history"] // geo["kv_rows_per_block"], publications[32]) for c in replay["ctas"]}
        expected = {(u,h,q) for u in range(record["batch"]) for h in range(geo["heads"]) for q in range(geo["query_blocks"])}
        if set(ctas) != expected:
            raise ValueError(f"Unmatched logical CTA assignments in {path}")
        data[arm] = dict(ctas=ctas, pub=publications, model=record["model"], tiles_per_step=geo["delivery_rows"]//geo["kv_rows_per_block"], finish=(replay["attn"][0][1]-offset)/1000)
        controls = [json.loads((run/f"control-{arm}-{b}.json").read_text()) for b in (1,2)]
        control[arm] = mean(c["host_mean_ms"] for c in controls)
    return data, control, (records, replays, events)


def rectangles(ax, spans, y, height, color):
    # Exact width in data coordinates; zoom views resolve sub-microsecond waits.
    polys = [[(a,y-height/2),(b,y-height/2),(b,y+height/2),(a,y+height/2)] for a,b in spans if b > a]
    if polys:
        ax.add_collection(PolyCollection(polys, facecolors=color, edgecolors="none", zorder=3))


def decorate(ax, xlim, labels, ylimits, labelsize=9):
    ax.set(xlim=xlim, ylim=ylimits, yticks=[n for n,_ in labels], yticklabels=[t for _,t in labels])
    ax.tick_params(axis="y", length=0, pad=6, labelsize=labelsize, colors=INK)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8.5, length=3)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, min_n_ticks=3))
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.55)
    ax.spines[["top","left","right"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def annotation(fig, x, y, label, size=10, *, bold=False, color=INK, **kw):
    fig.text(x, y, label, va="top", fontsize=size, weight="bold" if bold else "normal", color=color, **kw)


def legend(fig, x, y):
    handles = [Patch(facecolor=PRODUCER,label="Producer waits for RDMA progress"),
               Patch(facecolor=K_STAGE,label="Consumer waits for staged K"),
               Patch(facecolor=V_STAGE,label="Consumer waits for staged V"),
               Patch(facecolor=MATH,label="Historical QK / PV"),
               Patch(facecolor=OVERLAP,label="Math during later-tile RDMA wait"),
               Line2D([],[],marker="|",ls="",ms=9,color=PUBLICATION,label="CPU readiness publication")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x,y), ncol=6, frameon=False,
               fontsize=8.0, borderaxespad=0, handlelength=1.0, handletextpad=.4, columnspacing=1.15)


def lane_panel(ax, entry, limits, pick, zoom=False):
    pubs, lane = entry["pub"], entry["ctas"][pick]
    levels = {0:"KV ready", 1:"Producer WG0  ·  RDMA", 2:"Consumer WG1  ·  stage", 3:"Consumer WG1  ·  math",
              4:"Consumer WG2  ·  stage", 5:"Consumer WG2  ·  math"}
    labels = list(levels.items())
    for y in levels:
        ax.axhline(y, color=GRID, lw=.65, zorder=0)
    steps=list(pubs)
    for i,(step, stamp) in enumerate(pubs.items()):
        if not limits[0] <= stamp <= limits[1]:
            continue
        ax.vlines(stamp,-.24,.24, color=PUBLICATION, lw=1.0)
        if (zoom and step == 32) or (not zoom and (i == 0 or step == 32 or i % max(1,len(steps)//4) == 0 and i < len(steps)-2)):
            tiles = entry["tiles_per_step"]
            previous = steps[i-1] if i else 0
            ids = tile_label((32-previous)*tiles-1,(32-step)*tiles)
            label = f"C{step} · {ids}" if zoom else str(step)
            ax.text(stamp, -.43, label, ha="center", va="center", color=PUBLICATION, fontsize=7.8)
    rectangles(ax, lane["p"], 1, .50, PRODUCER)
    for j, waits in enumerate(lane["c"]):
        base = 2+2*j
        rectangles(ax, waits["k"], base, .5, K_STAGE)
        rectangles(ax, waits["v"], base, .5, V_STAGE)
        rectangles(ax, waits["math"], base+1, .42, MATH)
        rectangles(ax, waits["overlap"], base+1, .42, OVERLAP)
    if not zoom:
        finish=entry["finish"]
        ax.vlines(finish,-.27,5.4, color=INK, ls=(0,(2,2)), lw=.9)
    decorate(ax, limits, labels, (5.56,-.83), 8.2 if zoom else 9)


def overview(data, control, limits):
    fig=plt.figure(figsize=(14.0,10.55),facecolor="white")
    annotation(fig,.035,.972,"Where the producer and consumer warpgroups wait",21,bold=True)
    annotation(fig,.036,.927,f"Model {data['tile']['model']}  /  batch 1  /  4,096 history tokens  /  layer 1  /  CPU verbs, no GPU relay",
               11.5,color=MUTED)
    legend(fig,.035,.890)
    annotation(fig,.036,.844,"One logical output tile across the full layer",13,bold=True)
    annotation(fig,.036,.819,"User 0  /  head 0  /  query block 0. Timelines are aligned at each replay’s layer-1 dispatch. Readiness ticks show cumulative chunks.",10,color=MUTED)
    pick=(0,0,0)
    for arm,top in (("layer",.776),("tile",.572)):
        lane=data[arm]["ctas"][pick]
        annotation(fig,.045,top,f"{TITLE[arm]}   ·   SM {lane['sm']}   ·   CTA {lane['block'][0]}   ·   layer exits at {data[arm]['finish']:,.1f} µs",11,bold=True)
        durations = [sum(b-a for a,b in lane["p"])]
        for group in lane["c"]:
            durations.extend(sum(b-a for a,b in group[p]) for p in ("k", "v"))
        p,k0,v0,k1,v1 = durations
        annotation(fig,.954,top,
                   f"Blocked µs    Producer {p:,.1f}    ·    WG1 K/V {k0:,.1f} / {v0:,.1f}    ·    WG2 K/V {k1:,.1f} / {v1:,.1f}",
                   8.5,ha="right",color=MUTED)
        ax=fig.add_axes([.145,top-.153,.805,.136])
        lane_panel(ax, data[arm], limits, pick)
        if arm == "tile":
            a, b = data["tile"]["finish"], data["layer"]["finish"]
            ax.vlines(b, 3.45, 4.1, color=INK, ls=":", lw=.9)
            ax.annotate("", xy=(b,4.0), xytext=(a,4.0),
                        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2, shrinkA=0, shrinkB=0))
            ax.text((a+b)/2, 3.63, f"{b-a:.1f} µs", ha="center", va="bottom", fontsize=8, color=INK)
    annotation(fig,.036,.348,"At the final KV publication",13,bold=True)
    times=list(data["tile"]["pub"].values())
    cadence=median([b-a for a,b in zip(times,times[1:])]) if len(times)>1 else 12.
    left_us, right_us = min(10.,cadence*.64), min(14.,cadence*1.3)
    annotation(fig,.036,.323,"Both windows are aligned on the update reaching chunk 32. Its label identifies every newly released KV tile in that replay.",9.5,color=MUTED)
    for arm,left in (("layer",.130),("tile",.630)):
        stamp=data[arm]["pub"][32]
        annotation(fig,left,.289,TITLE[arm],10.5,bold=True)
        ax=fig.add_axes([left,.145,.335,.12])
        lane_panel(ax, data[arm], (stamp-left_us,stamp+right_us), pick, zoom=True)
        ax.set_xlabel("Time since layer-1 dispatch (µs)",fontsize=8.5)
    gain=data["layer"]["finish"]-data["tile"]["finish"]
    annotation(fig,.037,.082,f"Traced dispatch-to-exit saving  {gain:+.1f} µs"
               f"       |       Uninstrumented request  {control['layer']:.3f} → {control['tile']:.3f} ms"
               f"   ({1000*(control['layer']-control['tile']):+.1f} µs saved)",11,bold=True)
    annotation(fig,.037,.050,"Producer intervals span an insufficient progress poll through readiness observation. Consumer intervals span a nonready K/V barrier probe through return from the original wait.",9,color=MUTED)
    annotation(fig,.037,.031,"Wait bars include candidate and history K/V. Math bars cover history. Page 2 shows all output CTAs. Page 3 identifies the history tiles at every publication.",9,color=MUTED)
    return fig


def atlas(data, limits):
    fig=plt.figure(figsize=(15.4,12.0),facecolor="white")
    annotation(fig,.033,.970,f"Measured waits across all {len(data['tile']['ctas'])} output CTAs · Model {data['tile']['model']}",21,bold=True)
    annotation(fig,.034,.929,"Each row identifies a user / head / query block and its physical SM / CUDA block. From top to bottom, the strips show producer WG0, consumer WG1 and consumer WG2.",10.8,color=MUTED)
    handles=[Patch(facecolor=c,label=n) for c,n in ((PRODUCER,"Producer · RDMA progress"),(K_STAGE,"Consumer · staged K"),(V_STAGE,"Consumer · staged V"))]
    handles.append(Line2D([],[],marker="|",ls="",ms=8,color=PUBLICATION,label="CPU readiness publication"))
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.033,.899),frameon=False,ncol=4,
               fontsize=9.4,borderaxespad=0,handlelength=1.3,columnspacing=1.7)
    for arm,left in (("layer",.139),("tile",.627)):
        entry=data[arm]
        annotation(fig,left-.101,.849,TITLE[arm],13,bold=True)
        annotation(fig,left-.101,.821,"U/H/Q     SM/CTA",8,color=MUTED)
        ax=fig.add_axes([left,.112,.339,.684])
        labels=[(-1.45,"KV ready")]
        for step,stamp in entry["pub"].items():
            ax.vlines(stamp,-1.78,-1.15,color=PUBLICATION,lw=.85)
        for i,key in enumerate(sorted(entry["ctas"])):
            lane=entry["ctas"][key]
            u,h,q=key
            labels.append((i,f"{u}/{h}/{q}    {lane['sm']:>3}/{lane['block'][0]:>3}"))
            if i%8==0:
                ax.axhline(i-.5,color=GRID,lw=.8)
            for shift in (-.28,0,.28):
                ax.hlines(i+shift, limits[0], limits[1], color=GRID,lw=.35,zorder=0)
            rectangles(ax,lane["p"],i-.28,.21,PRODUCER)
            for j,waits in enumerate(lane["c"]):
                rectangles(ax,waits["k"],i+j*.28,.21,K_STAGE)
                rectangles(ax,waits["v"],i+j*.28,.21,V_STAGE)
        decorate(ax,limits,labels,(len(entry["ctas"])-.25,-2.05),8.2)
        for label in ax.get_yticklabels()[1:]:
            label.set_fontfamily("DejaVu Sans Mono")
        ax.set_xlabel("Time since layer-1 dispatch (µs)",fontsize=9)
    annotation(fig,.036,.067,"Colored widths measure elapsed time on the sampled lanes. Empty strips indicate no measured blocking interval of that class.",10,color=MUTED)
    annotation(fig,.036,.044,"Data use block 1, replay 1 of each wait policy. Timelines are aligned independently at dispatch.",9,color=MUTED)
    return fig


def make_plot(run, output):
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":MUTED,"pdf.fonttype":42})
    data,control,publications=read_data(run)
    stem = f"{data['tile']['model'].lower()}-b1-4k-warpgroup-waits"
    output.mkdir(exist_ok=True,parents=True)
    extent = [t for d in data.values() for t in d["pub"].values()] + [d["finish"] for d in data.values()]
    span=max(extent)-min(extent)
    limits=(min(0,min(extent))-span*.025, max(extent)+span*.015)
    first,second=overview(data,control,limits),atlas(data,limits)
    first.savefig(output/(stem+".png"),dpi=175)
    second.savefig(output/(stem+"-all-ctas.png"),dpi=175)
    third = draw_publications(*publications, output)
    for extension in ("pdf", "png"):
        third.savefig(output / f"kv-publications.{extension}", dpi=172)
    with PdfPages(output/(stem+".pdf")) as pdf:
        pdf.savefig(first)
        pdf.savefig(second)
        pdf.savefig(third)
    plt.close(first)
    plt.close(second)
    plt.close(third)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    make_plot(args.run,args.output)
