"""Bound the role of the physical link and retain paired pre-delivery evidence."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

from tables import read_csv, table
from shapes import BATCHES, HISTORIES, MODELS

BYTES_PER_SECOND = 50e9 * 4096 / 4122
COLORS = {"fetch": "#76aec5", "wire": "#c98867", "unresolved": "#e6c36d"}
LABELS = {"fetch": "Measured fetch wins", "wire": "Wire floor exceeds recompute",
          "unresolved": "Wire floor fits, loss needs attribution"}


def key(row):
    return row["model"], int(row["B"]), int(row["H"])


def classify(release, profiles):
    payload = {key(r): int(r["wire_payload_bytes"]) for r in read_csv(release / "roof/speed-rooflines.csv")
               if r["workflow"] == "fetch" and r["measured_ms"]}
    pairs = {key(r): r for r in read_csv(profiles / "fp8-fetch/request/paired.csv")}
    output = []
    for r in read_csv(release / "breakeven/breakeven-matrices.csv"):
        if r["comparison"] != "cpu-tile":
            continue
        shape = key(r)
        ft, rt = float(r["fetch_ms"]), float(r["recompute_ms"])
        model, batch, history = shape
        wire_ms = payload[shape] * 1000 / BYTES_PER_SECOND
        cause = "fetch" if ft < rt else ("wire" if wire_ms > rt else "unresolved")
        paired = pairs.get(shape, {})
        output.append(dict(model=model, B=batch, H=history, classification=cause,
                           fetch_ms=ft, recompute_ms=rt, packed_payload_bytes=payload[shape],
                           wire_floor_ms=wire_ms,
                           paired_pre_delivery_saving_us=paired.get("physical_minus_ready_paired_median_host_us", "")))
    required = {(m, b, h) for m in MODELS for b in BATCHES for h in HISTORIES}
    if {key(r) for r in output} != required or len(output) != len(required):
        raise ValueError("Incomplete physical CPU per-tile comparison")
    return output


def render(rows, out):
    index = {key(r): r for r in rows}
    categories = list(COLORS)
    fig, axes = plt.subplots(3, 1, figsize=(14.5, 8.4), sharex=True)
    fig.subplots_adjust(left=.065, right=.985, bottom=.18, top=.85, hspace=.45)
    for model, ax in zip(MODELS, axes):
        grid = [[index[model,b,h] for h in HISTORIES] for b in BATCHES]
        ax.imshow([[categories.index(r["classification"]) for r in row] for row in grid], origin="lower",
                  aspect="auto", interpolation="nearest", cmap=ListedColormap(list(COLORS.values())), vmin=-.5, vmax=2.5)
        for i,row in enumerate(grid):
            for j,r in enumerate(row):
                if r["paired_pre_delivery_saving_us"] != "":
                    ax.add_patch(Rectangle((j-.49,i-.48),.98,.96,fill=False,edgecolor="#263841",lw=1.5))
        ax.set_title(f"Model {model}",loc="left",fontsize=11,weight="bold")
        ax.set_yticks(range(len(BATCHES)),labels=BATCHES)
        ax.set_xticks(range(len(HISTORIES)),labels=[f"{h:,}" for h in HISTORIES],rotation=40,ha="right")
        ax.set_xticks([i-.5 for i in range(len(HISTORIES)+1)],minor=True)
        ax.set_yticks([i-.5 for i in range(len(BATCHES)+1)],minor=True)
        ax.grid(which="minor",color="white",lw=.9)
        ax.tick_params(which="both",length=0,labelsize=9)
        ax.set_ylabel("Batch size")
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1].set_xlabel("History tokens per user")
    fig.text(.065,.956,"FP8 fetch losses and the InfiniBand payload floor",fontsize=20,weight="bold")
    fig.text(.065,.905,"CPU verbs with per-tile waits, matched BF16 recompute, 1,024 candidates per user. "
             "Outlines identify workloads with independent pre-delivery controls.",fontsize=10.5)
    fig.legend(handles=[Patch(facecolor=COLORS[k],label=LABELS[k]) for k in categories if
                        any(r["classification"]==k for r in rows)],loc="lower center",ncol=3,frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(out/f"causes.{ext}",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release",type=Path)
    parser.add_argument("profiles",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows = classify(args.release,args.profiles)
    table(args.out/"causes.csv",rows)
    render(rows,args.out)
