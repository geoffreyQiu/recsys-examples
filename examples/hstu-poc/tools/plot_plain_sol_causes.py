"""Plot the original §4.1 grid and the additional plain-run measurements.

Usage: python3 plot_plain_sol_causes.py RESULTS_DIR [--out OUTPUT_DIR]
Inputs are the paired cells.csv and root_causes.csv from the plain SOL study.
"""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle


MODELS = ("S", "M", "L")
BATCHES = (1, 2, 4, 8, 16, 32)
FOCUS = ("M", 4, 4096)
INK, SUBTLE = "#172b37", "#455b65"
COLORS = {
    "fetch": "#a4cfee", "wire": "#eda78e", "work": "#f5d588",
    "hidden": "#c9b5df", "timing": "#9fd6b9", "mixed": "#bac2ca",
}
LABELS = {
    "fetch": ("Fetch wins", "Remote KV has lower measured latency."),
    "wire": ("Even peak link bandwidth is too slow", "KV bytes ÷ peak payload bandwidth exceeds recompute latency."),
    "work": ("Fetch still loses with ideal tile delivery", "The bytes fit. Delivery plus dependent GPU work takes longer."),
    "hidden": ("Transfer is hidden", "The cached forward itself costs more than recompute."),
    "timing": ("Both ideal controls flip the winner", "Physical fetch loses. Both peak-delivery controls win."),
    "mixed": ("Peak-delivery controls disagree", "Physical fetch loses. The cause is unresolved at this margin."),
}
BASE_KEYS = ("fetch", "wire", "work", "hidden")


@dataclass(frozen=True)
class Cell:
    ratio: float
    cause: str
    original: bool
    fetch_us: float
    recompute_us: float
    wire_us: float


def keyed_csv(path):
    with path.open(newline="") as src:
        rows = list(csv.DictReader(src))
    keyed = {(r["model"], int(r["B"]), int(r["L"])): r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Duplicate shape in {path}")
    return keyed


def classify(fetch, full, wire, evidence):
    if fetch == full:
        raise ValueError("Exact latency tie requires a separate category")
    if fetch < full:
        return "fetch"
    if wire > full:
        return "wire"
    # Both GPU controls compare the real candidate forward against a matched full
    # recompute. One gates inside attention; the other drives the stock consumer.
    timer = float(evidence["ideal_gpu_delta_us"])
    stock = float(evidence["unchanged_attention_peak_minus_recompute_gpu_us"])
    if timer * stock <= 0:
        return "mixed"
    if timer < 0:
        return "timing"
    if evidence["interpretation"].startswith("arrival hidden;"):
        return "hidden"
    return "work"


def load(folder):
    raw = keyed_csv(folder / "cells.csv")
    causes = keyed_csv(folder / "root_causes.csv")
    if raw.keys() != causes.keys():
        raise ValueError("Case sets differ between the paired timing and cause tables")
    cells = {}
    for key, row in raw.items():
        fetch, full, wire = (float(row[k]) for k in ("fetch_us", "recompute_us", "wire_floor_us"))
        cells[key] = Cell(full / fetch, classify(fetch, full, wire, causes[key]),
                          bool(row["published_class"]), fetch, full, wire)
    return cells


def title(fig, heading, subtitle):
    fig.text(.057, .946, heading, fontsize=21, weight="bold", color=INK, va="top")
    fig.text(.058, .875, subtitle, fontsize=11, color=SUBTLE, va="top")


def legend(fig, keys, cols, y, row_gap):
    col_width = .93 / cols
    for idx, key in enumerate(keys):
        x = .058 + (idx % cols) * col_width
        top = y - (idx // cols) * row_gap
        fig.add_artist(Rectangle((x, top-.018), .012, .024, transform=fig.transFigure,
                                 facecolor=COLORS[key], edgecolor="#50616a", lw=.6))
        name, description = LABELS[key]
        fig.text(x+.017, top, name, fontsize=10.2, weight="bold", color=INK, va="center")
        fig.text(x+.017, top-.036, description, fontsize=9.25, color=SUBTLE, va="center")


def matrix(ax, model, batches, histories, cells, original, digits):
    ax.set(xlim=(-.5, len(histories)-.5), ylim=(-.5, len(batches)-.5))
    ax.set_xticks(range(len(histories)), [f"{h / 1024:g}k" for h in histories])
    ax.set_yticks(range(len(batches)), [str(b) for b in batches])
    ax.tick_params(axis="both", length=0, pad=4, labelsize=9.5, colors=SUBTLE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, batch in enumerate(batches):
        for j, hist in enumerate(histories):
            key = (model, batch, hist)
            c = cells.get(key)
            box = (j-.49, i-.483)
            if c is None or c.original != original:
                if original:
                    ax.add_patch(Rectangle(box, .98, .966, fc="#f3f4f3", ec="#abb2b5",
                                           lw=.4, hatch="///"))
                continue
            ax.add_patch(Rectangle(box, .98, .966, facecolor=COLORS[c.cause], edgecolor="white", lw=.5))
            near_tie = abs(c.ratio - 1) <= .0046
            value = f"{c.ratio:.3f}*" if near_tie else f"{c.ratio:.2f}"
            ax.text(j, i, value,
                    ha="center", va="center", fontsize=digits-1.4 if original and near_tie else digits, color=INK,
                    weight="bold" if key==FOCUS else "normal")
            if key == FOCUS:
                ax.add_patch(Rectangle((j-.455, i-.444), .91, .888, fill=False, ec=INK, lw=1.7))


def base_figure(cells):
    coarse = {key for key,c in cells.items() if c.original}
    histories = sorted({h for _,_,h in coarse})
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.6))
    fig.subplots_adjust(left=.062, right=.989, top=.741, bottom=.362, wspace=.125)
    title(fig, "When does remote KV fetch beat full recompute?",
          f"{len(coarse)} measured cases  ·  CPU verbs per tile, no GPU relay  ·  One H100 and one 49.685 GB/s payload link  ·  256 candidates per user")
    for ax, model in zip(axes, MODELS):
        matrix(ax, model, BATCHES, histories, cells, True, 8.9)
        ax.set_title(f"Model {model}", loc="left", fontsize=15, weight="bold", color=INK, pad=8)
    axes[0].set_ylabel("Users per batch", color=SUBTLE, fontsize=10)
    fig.text(.52, .286, "History per user (1k = 1,024 tokens)", ha="center", color=SUBTLE, fontsize=10)
    legend(fig, BASE_KEYS, cols=2, y=.210, row_gap=.085)
    fig.text(.058, .031, "Cell value = recompute latency ÷ fetch latency. Above 1 favors fetch.   "
             "* Within 0.46% of parity.   Hatched cells exceeded memory.", fontsize=9.2, color=SUBTLE)
    focus = cells[FOCUS]
    fig.text(.988, .031, f"Outlined case · wire floor {focus.wire_us/1000:.3f} ms, recompute {focus.recompute_us/1000:.3f} ms.",
             ha="right", fontsize=9.2, color=SUBTLE)
    return fig


def fine_figure(cells):
    extra = {key for key,c in cells.items() if not c.original}
    fig, axes = plt.subplots(3, 1, figsize=(15.7, 8))
    fig.subplots_adjust(left=.080, right=.979, top=.795, bottom=.331, hspace=.85)
    title(fig, "Near break-even, what determines the winner?",
          f"{len(extra)} additional measured cases  ·  Same isolated CPU-verbs forward  ·  Each panel shows the extra history lengths sampled for that model")
    for ax, model in zip(axes, MODELS):
        histories = sorted({h for m,_,h in extra if m == model})
        batches = sorted({b for m,b,_ in extra if m == model})
        matrix(ax, model, batches, histories, cells, False, 9.6)
        ax.set_title(f"Model {model}", loc="left", fontsize=13, weight="bold", color=INK, pad=4)
        ax.set_ylabel("Users", color=SUBTLE, fontsize=9)
    fig.text(.53,.267,"History per user (1k = 1,024 tokens)", ha="center", fontsize=10, color=SUBTLE)
    legend(fig, ("fetch","wire","work","timing","mixed"), cols=3, y=.190, row_gap=.085)
    fig.text(.058,.025,"Cell value = recompute latency ÷ fetch latency. Above 1 favors fetch.   "
             "* Within 0.46% of parity.   Blank cells have no additional measurement.", fontsize=9.2, color=SUBTLE)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    folder = args.out or args.results
    folder.mkdir(parents=True, exist_ok=True)
    cells = load(args.results)
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42})
    with PdfPages(folder / "rdma-cause-map.pdf") as pdf:
        for name, figure in (("rdma-cause-map",base_figure), ("rdma-cause-map-fine",fine_figure)):
            fig = figure(cells)
            fig.savefig(folder / f"{name}.png", dpi=180, facecolor="white")
            pdf.savefig(fig, facecolor="white")
            plt.close(fig)


if __name__ == "__main__":
    main()
