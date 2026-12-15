"""Compare three installed FP8 fetch paths after verifying the complete held-out grid."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle

from tables import read_csv, table
from registers import parse_route
from shapes import BASIC, BATCHES, HISTORIES, MODELS, RAW, TILE, WAIT

ORDER = (BASIC, TILE, RAW)
TIE = 0.0046
LABEL = {BASIC: "basic", TILE: "CPU tile", RAW: "raw tile"}
FIELD = {BASIC: "basic", TILE: "cpu_tile", RAW: "raw_tile"}
RECEIPTS = ("bytes", "packed_bank_sha256", "variant_slots_sha256", "candidate_ids_sha256", "score_sha256")


def identity(row):
    return (row["model"], int(row["B"]), int(row["H"]), row["mode"])


def choose(timings):
    best = min(timings.values())
    return next(mode for mode in ORDER if timings[mode] <= best * (1 + TIE))


def published_measurements(release, transport):
    expected = set(product(MODELS, BATCHES, HISTORIES, ORDER))
    records = {}
    paths = {}
    for row in read_csv(release / "fetch-heldout.csv"):
        key = identity(row)
        if key in records or key[-1] != TILE:
            raise ValueError(f"Duplicate or unexpected CPU-tile row {key}")
        records[key] = (row["producer"], float(row["host_mean_ms"]), row["job"])
        paths[Path(row["source"])] = row["job"]
    for row in read_csv(transport / "transport-heldout.csv"):
        key = identity(row)
        if key in records or key[-1] not in (RAW, BASIC):
            raise ValueError(f"Duplicate or unexpected secondary transport row {key}")
        records[key] = (row["installed"], float(row["mean_ms"]), row["holdout_job"])
    actual = set(records)
    if actual != expected:
        missing = sorted(expected - actual)
        raise ValueError(f"Expected all {len(expected)} physical transport measurements; "
                         f"missing {len(missing)} (first: {missing[:3]}), extra {len(actual - expected)}.")
    return records, paths


def measurements(release, transport_directory=None):
    if transport_directory is None:
        transport_directory = release / "transport-full"
        if not transport_directory.exists():
            transport_directory = release / "transport"
    published, origins = published_measurements(release, transport_directory)
    index = read_csv(release / "raw-archive.csv")
    hashes = {Path(row["file"]): row["sha256"] for row in index if row["stage"] == "physical"}
    for row in read_csv(transport_directory / "transport-archive.csv"):
        if row["phase"] == "holdout":
            path = Path(row["source"])
            if path in origins:
                raise ValueError(f"Duplicated archive path {path}")
            origins[path] = row["job"]
            hashes[path] = row["sha256"]

    policy_hash = hashlib.sha256((release / "selection.json").read_bytes()).hexdigest()
    blocks = defaultdict(dict)
    receipts = {}
    binaries = {}
    for path, job in origins.items():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[path]:
            raise ValueError(f"Raw archive hash mismatch at {path}")
        for line in data.splitlines():
            raw = json.loads(line)
            if raw["arm"] != "installed":
                continue
            key = identity(raw)
            model, b, h, mode = key
            producer, _, expected_job = published[key]
            layers, heads, dim = {"S":(3,4,128), "M":(8,4,256), "L":(8,8,256)}[model]
            stamp = tuple(raw[col] for col in RECEIPTS)
            if (raw["job"] != job or expected_job != job or raw["workflow"] != "fetch"
                    or raw["C"] != 1024 or raw["producer"] != producer
                    or raw["captured_layers"] != layers or raw["captured_policy"] != [producer] * layers
                    or raw["policy_sha256"] != policy_hash or raw["wait_word"] & 63 != WAIT[mode]
                    or (raw["producer_reg"], raw["math_reg"]) != parse_route(producer)[1:]
                    or raw["bytes"] != 2*b*layers*h*heads*(dim+4)
                    or stamp != receipts.setdefault(key[:3], stamp)
                    or len(raw["binary_sha256"]) != 64
                    or binaries.setdefault(key, raw["binary_sha256"]) != raw["binary_sha256"]):
                raise ValueError(f"Unmatched workload, register quota, or captured path for {key}")
            samples = raw["host_samples_ms"]
            block = raw["block"]
            if (block in blocks[key] or len(samples) != raw["n"] or not samples
                    or not all(math.isfinite(v) and v > 0 for v in samples)
                    or not math.isclose(raw["host_mean_ms"], fmean(samples), rel_tol=1e-12)):
                raise ValueError(f"Invalid timing block {block} for {key}")
            blocks[key][block] = samples

    rows = []
    for m, b, h in product(MODELS, BATCHES, HISTORIES):
        means, p50 = {}, {}
        row = dict(model=m, B=b, H=h, candidates=1024)
        for mode in ORDER:
            key = (m,b,h,mode)
            runs = blocks[key]
            if set(runs) != {0, 1, 2}:
                raise ValueError(f"Each cell requires three installed holdout blocks for {key}")
            producer, means[mode], job = published[key]
            if not math.isclose(fmean(fmean(v) for v in runs.values()), means[mode], rel_tol=1e-12):
                raise ValueError(f"Published mean differs from raw blocks for {key}")
            p50[mode] = median(x for v in runs.values() for x in v)
            _, prod, math_reg = parse_route(producer)
            prefix = FIELD[mode]
            row.update({prefix+"_ms": means[mode], prefix+"_p50_ms": p50[mode],
                        prefix+"_producer": producer, prefix+"_job": job, prefix+"_producer_reg": prod,
                        prefix+"_math_reg": math_reg, prefix+"_binary_sha256": binaries[key],
                        prefix+"_samples": sum(len(v) for v in runs.values())})
        best, shown, p50_pick = min(ORDER, key=means.get), choose(means), choose(p50)
        row.update(strict_fastest=best, displayed_mode=shown, displayed_by_p50=p50_pick,
                   display_changes_by_p50=shown!=p50_pick)
        for name, mode in (("strict", best), ("displayed", shown), ("raw", RAW)):
            row[name+"_delta_pct"] = 100 * (means[mode] / means[BASIC] - 1)
            row[name+"_saved_us"] = 1000 * (means[BASIC] - means[mode])
        rows.append(row)
    return rows


def panel(ax, lookup, model, raw_only, cmap, norm):
    for y,b in enumerate(BATCHES):
        for x,h in enumerate(HISTORIES):
            r = lookup[model,b,h]
            change = r["raw_delta_pct" if raw_only else "displayed_delta_pct"]
            label = f"{change:+.1f}%" if abs(change)>=0.05 else "0.0%"
            if not raw_only:
                tag = LABEL[r["displayed_mode"]] + ("†" if r["display_changes_by_p50"] else "")
                label = tag + "\n" + label
            fill = cmap(norm(change))
            ax.add_patch(Rectangle((x-.5,y-.5),1,1,facecolor=fill,edgecolor="white",linewidth=.75))
            ax.text(x,y,label,ha="center",va="center",fontsize=8,linespacing=1.02,color="#112935")
    ax.set(xlim=(-.5,len(HISTORIES)-.5),ylim=(-.5,len(BATCHES)-.5),
           xticks=range(len(HISTORIES)),yticks=range(len(BATCHES)))
    ax.set_xticklabels([f"{h:,}" for h in HISTORIES],rotation=35,ha="right",rotation_mode="anchor")
    ax.set_yticklabels(BATCHES)
    ax.tick_params(axis="both",length=0,pad=3,labelsize=8.8)
    ax.set_ylabel("Batch size")
    for sp in ax.spines.values():
        sp.set_visible(False)


def footer(fig, norm, cmap, span, detail):
    y = .088 if detail else .074
    limits = sorted({v for v in (1,10,span) if v<=span})
    ticks = [-v for v in reversed(limits)] + [0] + limits
    cb = fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.365,y,.27,.012]),
                      orientation="horizontal",ticks=ticks)
    cb.ax.set_xticklabels([f"{v:+d}%" if v else "0%" for v in ticks])
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=2,labelsize=8)
    cb.outline.set_visible(False)
    fig.text(.5,.015, "Within 0.46% of the best mean, prefer basic verbs, then no-relay CPU tile, then raw GDAKI tile.    "
             "† Selection changes when ranked by median request latency.", ha="center",fontsize=9,color="#344d59")


def render(rows, out):
    lookup = {(r["model"],r["B"],r["H"]):r for r in rows}
    expected = set(product(MODELS,BATCHES,HISTORIES))
    if len(rows)!=len(expected) or set(lookup)!=expected:
        raise ValueError("Fastest matrix requires all 450 measured model/batch/history shapes")
    span = max(1,math.ceil(max(abs(r[k]) for r in rows for k in ("displayed_delta_pct","raw_delta_pct"))))
    cmap = LinearSegmentedColormap.from_list("latency", ["#428ba6","#f8f8f5","#c6795f"])
    norm = SymLogNorm(linthresh=1, vmin=-span, vmax=span, base=10)
    titles = ("Fastest of three, with tie preference","Raw GDAKI per-tile vs. basic CPU verbs")
    with PdfPages(out/"fastest-vs-basic.pdf") as pdf:
        fig, axes = plt.subplots(3,2,figsize=(28.6,11.9))
        fig.subplots_adjust(left=.034,right=.993,bottom=.16,top=.86,wspace=.07,hspace=.43)
        fig.text(.034,.962,"Fastest FP8 fetch relative to basic CPU verbs",fontsize=22,weight="semibold",color="#1c3543")
        fig.text(.034,.926,"1,024 candidates per user   ·   Each installed transport uses its release-selected FP8 producer   ·   Negative values indicate lower end-to-end latency",
                 fontsize=13,color="#344d59")
        for j,title in enumerate(titles):
            axes[0,j].set_title(title,loc="left",pad=23,fontsize=15)
        for i,model in enumerate(MODELS):
            for j in range(2):
                ax=axes[i,j]
                panel(ax,lookup,model,j==1,cmap,norm)
                ax.text(0,1.03,f"Model {model}",transform=ax.transAxes,fontsize=11,color="#253e4b")
                if i==2:
                    ax.set_xlabel("History tokens per user")
        footer(fig,norm,cmap,span,False)
        pdf.savefig(fig)
        fig.savefig(out/"fastest-vs-basic.png",dpi=145,facecolor="white")
        plt.close(fig)
        # Each model gets a full-width detail page for reading numeric cells without horizontal panning.
        for model in MODELS:
            fig,axes=plt.subplots(2,1,figsize=(14.9,8.0))
            fig.subplots_adjust(left=.057,right=.989,bottom=.211,top=.813,hspace=.57)
            fig.text(.057,.953,f"Model {model}  ·  FP8 fetch relative to basic CPU verbs",
                     fontsize=18,weight="semibold",color="#1c3543")
            fig.text(.057,.901,"1,024 candidates per user   ·   Measured end-to-end latency change   ·   Negative values indicate lower latency",
                     fontsize=10.5,color="#344d59")
            for j,ax in enumerate(axes):
                panel(ax,lookup,model,j==1,cmap,norm)
                ax.set_title(titles[j],loc="left",fontsize=12,pad=7)
            axes[-1].set_xlabel("History tokens per user")
            footer(fig,norm,cmap,span,True)
            pdf.savefig(fig)
            plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("release",type=Path)
    p.add_argument("--out",type=Path,help="Destination for regenerated tables and figures")
    p.add_argument("--transport-directory",type=Path,help="Directory with the complete held-out transport table and archive index")
    args=p.parse_args()
    rows=measurements(args.release,args.transport_directory)
    out=args.out or args.release/"fastest"
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as staging:
        staging=Path(staging)
        table(staging/"fastest-vs-basic.csv",rows)
        render(rows,staging)
        for file in staging.iterdir():
            file.replace(out/file.name)


if __name__=="__main__":
    main()
