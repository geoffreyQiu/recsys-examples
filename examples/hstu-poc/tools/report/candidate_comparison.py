"""Plot the measured M/B4 latency ratio on the histories common to four campaigns."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator


def load_ratios(path, history_key, fetch_key, recompute_key, comparison=None):
    ratios = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            if row["model"] != "M" or row["B"] != "4":
                continue
            if comparison is not None and row["comparison"] != comparison:
                continue
            h = int(row[history_key])
            fetch, recompute = float(row[fetch_key]), float(row[recompute_key])
            if min(fetch, recompute) <= 0 or h in ratios:
                raise ValueError(f"Invalid or duplicate M/B4 measurement at {h} in {path}")
            ratios[h] = recompute / fetch
    return ratios


def plot(project):
    data = project / "results"
    bf16, fp8 = data / "bf16", data / "fp8"
    series = [
        ("BF16 · 256 candidates", "#9a552b", "o", load_ratios(
            bf16 / "c256/paired/cells.csv", "L", "fetch_us", "recompute_us")),
        ("BF16 · 1,024 candidates", "#275a97", "s", load_ratios(
            bf16 / "c1024/matrix.csv", "H", "tile_ms", "recompute_ms")),
        ("BF16 · 2,048 candidates", "#906490", "^", load_ratios(
            bf16 / "c2048/matrix.csv", "H", "tile_ms", "recompute_ms")),
        ("FP8 · 1,024 candidates", "#16766a", "D", load_ratios(
            fp8 / "c1024/breakeven/breakeven-matrices.csv", "H", "fetch_ms",
            "recompute_ms", "cpu-tile")),
    ]
    histories = sorted(set.intersection(*(set(values) for _, _, _, values in series)))
    if len(histories) != 12 or histories[0] != 512 or histories[-1] != 32768:
        raise ValueError(f"Unexpected common history grid: {histories}")
    fig, ax = plt.subplots(figsize=(9.6, 3.4), layout="constrained")
    for label, color, marker, values in series:
        ax.plot(histories, [values[h] for h in histories], label=label, color=color,
                marker=marker, markersize=4, linewidth=1.8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ticks = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    ax.set_xticks(ticks, ["512", "1,024", "2,048", "4,096", "8,192", "16,384", "32,768"])
    y_ticks = [.6, .8, 1, 1.5, 2, 3]
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.set_yticks(y_ticks, [f"{t:g}×" for t in y_ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(480, 35000)
    ax.set_ylim(.57, 3.8)
    ax.set_xlabel("History tokens per user")
    ax.set_ylabel("Recompute latency / fetch latency")
    ax.axhline(1, color="#51606a", linewidth=.9, linestyle=(0,(4,3)), zorder=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4e8", linewidth=.7)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9)
    out = project / "docs/figs/candidates-m-b4.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    plot(parser.parse_args().project)
