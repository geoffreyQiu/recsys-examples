"""Rebuild the C256 BF16 single-stream comparison from the six archived rank-zero logs."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

MODES = ("raw.sfg.tile", "raw.pl.tile", "verbs.t4s.tile")
HISTORIES = (512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768)
SHAPES = set(itertools.product("SML", (1, 2, 4, 8, 16, 32), HISTORIES))
SKIPPED = {("L", 32, 24576), ("L", 32, 32768)}
TIE_PERCENT = 0.46


def read_mode(source, mode):
    seen = set()
    measured = {}
    for size in ("small", "full"):
        path = source / f"{size}_{mode}.rank0.jsonl"
        for line in path.read_text().splitlines():
            row = json.loads(line)
            shape = (row["config"], int(row["B"]), int(row["L"]))
            if shape in seen or (row["C"], row["gpus"], row["rank"], row["mode"]) != (256, 1, 0, mode):
                raise ValueError(f"Duplicate or wrong workload in {path}: {shape}")
            seen.add(shape)
            if "skipped" in row:
                if shape not in SKIPPED:
                    raise ValueError(f"Unexpected skipped workload in {path}: {shape}")
                continue
            latency = row["host_mean_ms"]
            if (not row["isolated"] or row["clock"] != "host" or row["n"] <= 0
                    or row["check_bad_words"] != 0 or not math.isfinite(latency) or latency <= 0):
                raise ValueError(f"Invalid measurement in {path}: {shape}")
            measured[shape] = latency
    if seen != SHAPES or measured.keys() != SHAPES - SKIPPED:
        raise ValueError(f"Incomplete grid for {mode}")
    return measured


def classify(change):
    if change < -TIE_PERCENT:
        return "faster"
    if change > TIE_PERCENT:
        return "slower"
    return "tie"


def compare(source, output):
    single, side, cpu = (read_mode(source, mode) for mode in MODES)
    fields = ("model", "batch", "history", "single_stream_ms", "side_stream_ms",
              "cpu_tile_ms", "single_vs_side_change_pct", "single_vs_side",
              "single_vs_cpu_change_pct", "single_vs_cpu")
    with output.open("w", newline="") as handle:
        rows = csv.writer(handle, lineterminator="\n")
        rows.writerow(fields)
        for shape in sorted(single, key=lambda s: ("SML".index(s[0]), s[1], s[2])):
            s, g, c = single[shape], side[shape], cpu[shape]
            side_change = 100 * (s / g - 1)
            cpu_change = 100 * (s / c - 1)
            rows.writerow((*shape, s, g, c, f"{side_change:.6f}", classify(side_change),
                           f"{cpu_change:.6f}", classify(cpu_change)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Archived results/p2ss directory")
    parser.add_argument("output", type=Path, help="Destination CSV file")
    options = parser.parse_args()
    compare(options.source, options.output)
