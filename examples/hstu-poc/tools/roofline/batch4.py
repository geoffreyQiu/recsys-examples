"""Generate the logical-KV and HBM request rooflines for Model M, B=4 from the plain-run campaign."""

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import FuncFormatter


MODEL, BATCH, CANDIDATES = "M", 4, 256
STEM = "m-b4-roofline"
BLUE, RED, INK = "#2371a3", "#af572d", "#243843"
# Conflict-free shared-memory bank service, using the study's H100 SXM tensor clock.
SHARED_BW = 132 * 1.83e9 * 32 * 4  # SMs × clocks/s × banks/SM × bytes/bank/clock


def save_figure(fig, out, stem):
    fig.savefig(out / f"{stem}.png", dpi=180, facecolor="white")
    fig.savefig(out / f"{stem}.pdf", dpi=180, facecolor="white", metadata={"CreationDate": None})


def read_slice(path):
    with path.open(newline="") as f:
        return [r for r in csv.DictReader(f) if r["model"] == MODEL and int(r["B"]) == BATCH]


def recompute_tiles(study):
    with (study / "symbols.csv").open(newline="") as f:
        symbols = {r["symbol_id"]: r["demangled"] for r in csv.DictReader(f)}
    tiles = {}
    with (study / "kernels.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if (r["model"], r["B"], r["mode"]) != (MODEL, str(BATCH), "recompute"):
                continue
            if r["category"] not in ("GEMM", "HSTU attention"):
                continue
            pattern = (
                r"_tst_(\d+)x(\d+)_"
                if r["category"] == "GEMM"
                else r"Hstu_fwd_kernel_traits<\(int\)\d+, \(int\)(\d+), \(int\)(\d+),"
            )
            match = re.search(pattern, symbols[r["symbol_id"]])
            if not match:
                raise ValueError(f"Unrecognized tile for {r['operation']}: {symbols[r['symbol_id']]}")
            shape = tuple(map(int, match.groups()))
            by_op = tiles.setdefault(int(r["L"]), {})
            if by_op.setdefault(r["operation"], shape) != shape:
                raise ValueError(f"Multiple tile shapes for {r['operation']} at L={r['L']}")
    return tiles


def recompute_shared_bytes(sol, history, tiles):
    """BF16 operand traffic under ideal reuse within each traced output tile."""
    layers, hidden, heads, head_dim = sol.CFG[MODEL]
    width = heads * head_dim
    tokens, scored = BATCH * (history + CANDIDATES), BATCH * CANDIDATES
    gemm_bytes = 0
    for op, m, n, k, count in (
        ("embedding GEMM", tokens, hidden, sol.EMB, 1),
        ("UVQK GEMM", tokens, 4 * width, hidden, layers),
        ("output GEMM", tokens, hidden, width, layers),
        ("head GEMM 1", scored, sol.M1, hidden, 1),
        ("head GEMM 2", scored, sol.M2, sol.M1, 1),
    ):
        tm, tn = tiles[op]
        # Stage each A and B panel once and read it once per output tile.
        inputs = k * (m * math.ceil(n / tn) + n * math.ceil(m / tm))
        gemm_bytes += count * 2 * sol.E * inputs

    qm, kn = tiles["attention"]
    attention_rows = 0
    for length, candidate in ((history, False), (CANDIDATES, True)):
        for start in range(0, length, qm):
            q = min(qm, length - start)
            if candidate:
                blocks = math.ceil(history / kn) + math.ceil(q / kn)
                keys = history + q
            else:
                blocks = math.ceil((start + q) / kn)
                keys = min(history, blocks * kn)
            # Stage Q once, read Q per key tile. Stage and read K and V once.
            attention_rows += q + blocks * q + 4 * keys
    return gemm_bytes, BATCH * layers * width * sol.E * attention_rows


def make_rows(study, sol):
    tiles = recompute_tiles(study)
    kernels = {(int(r["L"]), r["mode"]): r for r in read_slice(study / "kernel_groups.csv")}
    traces = {int(r["L"]): r for r in read_slice(study / "timelines_us.csv") if r["mode"] == "verbs.t4s.tile"}
    cells = sorted(read_slice(study / "cells.csv"), key=lambda r: int(r["L"]))
    rows = []
    for c in cells:
        h = int(c["L"])
        kv = sol.kv_bytes(MODEL, BATCH, h)
        assert kv == int(c["bytes"])
        tf = float(c["fetch_us"]) / 1e3
        tr = float(c["recompute_us"]) / 1e3
        w = sol.HW["nic"] / 1e9
        wire = kv / (w * 1e6)
        fetch_sol, parts = sol.sol_fetch(MODEL, BATCH, h)
        rec_sol = sol.sol_recompute(MODEL, BATCH, h)
        for calc, field in [
            (wire * 1e3, "wire_floor_us"),
            (fetch_sol * 1e6, "gpu_nic_roofline_us"),
            (rec_sol * 1e6, "recompute_roofline_us"),
        ]:
            assert math.isclose(calc, float(c[field]), rel_tol=1e-10)
        row = dict(
            history_tokens=h,
            kv_bytes=kv,
            wire_floor_ms=wire,
            fetch_host_ms=tf,
            recompute_host_ms=tr,
            local_hit_host_ms=float(c["local_us"]) / 1e3,
            measured_winner="fetch" if tf < tr else "recompute",
            fetch_over_wire_ms=tf - wire,
            payload_peak_GBs=w,
            required_to_tie_GBs=kv / (tr * 1e6),
            end_to_end_effective_GBs=kv / (tf * 1e6),
            interior_payload_GBs=float(traces[h]["interior_GBs"]),
            fetch_critical_path_SOL_ms=fetch_sol * 1e3,
            recompute_SOL_ms=rec_sol * 1e3,
            cached_compute_only_SOL_ms=parts["compute"] * 1e3,
            pcie_peak_GBs=sol.HW["pcie"] / 1e9,
            pcie_floor_ms=kv / sol.HW["pcie"] * 1e3,
        )
        for label, workflow, get_ops, native, measured_ms, sol_ms in (
            ("cached", "fetch", sol.ops_fetch, "local", tf, fetch_sol * 1e3),
            ("full", "recompute", sol.ops_recompute, "recompute", tr, rec_sol * 1e3),
        ):
            ops = get_ops(MODEL, BATCH, h)
            f = sum(o["flops"] for o in ops)
            attention = sum(o["flops"] for o in ops if o["part"] in ("ah", "ac"))
            gemm = sum(
                o["flops"] for o in ops if o["part"] in ("g1", "g2") or o["layer"] is None
            )  # embedding and scoring-head projections
            assert gemm + attention == f
            mem = sum(o["hbm"] for o in ops)
            # The fused operators already include the attention read. Remote fetch also deposits KV in HBM.
            request_hbm = mem + (kv if workflow == "fetch" else 0)
            gpu_ms = 1e3 * sum(o["t"] for o in ops)
            span_us = float(kernels[h, native]["graph_span_us"])
            row.update(
                {
                    label + "_tensor_FLOPs": f,
                    label + "_modeled_HBM_bytes": mem,
                    label + "_HBM_FLOPs_per_byte": f / mem,
                    label + "_native_graph_ms": span_us / 1e3,
                    label + "_native_TFLOPs_s": f / (span_us * 1e6),
                    label + "_gpu_ops_SOL_ms": gpu_ms,
                    label + "_gpu_ops_SOL_TFLOPs_s": f / (gpu_ms * 1e9),
                }
            )
            row.update(
                {
                    workflow + "_gemm_FLOPs": gemm,
                    workflow + "_attention_FLOPs": attention,
                    workflow + "_tensor_only_floor_ms": 1e3 * f / sol.HW["tensor"],
                    workflow + "_FLOPs_per_logical_KV_byte": f / kv,
                    workflow + "_request_modeled_HBM_bytes": request_hbm,
                    workflow + "_FLOPs_per_modeled_HBM_byte": f / request_hbm,
                    workflow + "_request_SOL_TFLOPs_s": f / (sol_ms * 1e9),
                    workflow + "_request_measured_TFLOPs_s": f / (measured_ms * 1e9),
                    workflow + "_fraction_of_request_SOL": sol_ms / measured_ms,
                    workflow + "_max_shared_bytes_per_KV_byte_at_tensor_peak": (f / kv)
                    * SHARED_BW
                    / sol.HW["tensor"],
                }
            )
        row["fetch_link_roof_TFLOPs_s"] = row["fetch_FLOPs_per_logical_KV_byte"] * w / 1000
        hbm_ratio = row["full_modeled_HBM_bytes"] / kv
        row["recompute_HBM_bytes_per_logical_KV_byte"] = hbm_ratio
        row["recompute_HBM_ridge_FLOPs_per_logical_KV_byte"] = sol.HW["tensor"] / sol.HW["hbm"] * hbm_ratio
        row["recompute_HBM_only_roof_TFLOPs_s"] = sol.HW["hbm"] / 1e12 * row["full_HBM_FLOPs_per_byte"]
        shared_gemm, shared_attn = recompute_shared_bytes(sol, h, tiles[h])
        shared_ratio = (shared_gemm + shared_attn) / kv
        row.update(
            recompute_modeled_shared_GEMM_bytes=shared_gemm,
            recompute_modeled_shared_attention_bytes=shared_attn,
            recompute_modeled_shared_bytes_per_KV_byte=shared_ratio,
            recompute_shared_ridge_FLOPs_per_logical_KV_byte=sol.HW["tensor"] / SHARED_BW * shared_ratio,
        )
        assert math.isclose(row["required_to_tie_GBs"] / w, wire / tr)
        assert (row["required_to_tie_GBs"] > row["end_to_end_effective_GBs"]) == (tr < tf)
        rows.append(row)
    return rows


def upper_bracket(rows):
    crossings = [
        (a, b)
        for a, b in zip(rows, rows[1:])
        if a["measured_winner"] == "recompute" and b["measured_winner"] == "fetch"
    ]
    return crossings[-1]


def paired_points(
    ax,
    x,
    ideal,
    measured,
    color,
    marker,
    connect_history=False,
    *,
    sol_size=49,
    sol_lw=1.3,
    measured_color=None,
):
    if connect_history:
        ax.plot(x, ideal, color=color, ls="--", lw=1.1, alpha=0.85)
        ax.plot(x, measured, color=color, lw=1.35)
    ax.vlines(x, measured, ideal, colors=color, lw=1, alpha=0.56)
    ax.scatter(
        x, ideal, marker=marker, facecolors="white", edgecolors=color, s=sol_size, linewidths=sol_lw, zorder=3
    )
    ax.scatter(x, measured, marker=marker, color=measured_color or color, s=15, linewidths=0, zorder=4)


def annotate_four(ax, x, y, color, offset, label="4k"):
    ax.annotate(
        label,
        (x, y),
        xytext=offset,
        textcoords="offset points",
        fontsize=9,
        weight="bold",
        color=color,
        arrowprops=dict(arrowstyle="-", color=color, lw=0.7, shrinkA=1, shrinkB=3),
    )


def tone(color, strength):
    """Blend an artist's color toward the figure's white background."""
    return tuple(1 - strength * (1 - v) for v in to_rgb(color))


def plot_hardware_roofs(ax, sol, *, include_rdma=False, split_labels=False, strength=1):
    left, right = ax.get_xlim()
    peak = sol.HW["tensor"] / 1e12
    ink = tone(INK, strength)
    ax.axhline(peak, color=ink, ls="--", lw=0.85)
    label_x = left * (1.055 if split_labels else 1.12)
    ax.annotate(
        f"Dense BF16\n{peak:.1f} TFLOP/s",
        (label_x, peak),
        xytext=(0, 4),
        textcoords="offset points",
        ha="left",
        va="bottom",
        linespacing=1.05,
        color=ink,
        fontsize=8.5,
        zorder=6,
    )
    resources = [("HBM", sol.HW["hbm"], RED, ":", f"{sol.HW['hbm'] / 1e12:.2f} TB/s")]
    if include_rdma:
        resources.append(("RDMA", sol.HW["nic"], BLUE, "--", f"{sol.HW['nic'] / 1e9:.3f} GB/s"))
    for name, bandwidth, color, style, rate_text in resources:
        color = tone(color, strength)
        knee = sol.HW["tensor"] / bandwidth
        ax.plot([left, knee, right], [left * bandwidth / 1e12, peak, peak], color=color, ls=style, lw=1.45)
        label_y = label_x * bandwidth / 1e12
        start, end = ax.transData.transform([(label_x, label_y), (2 * label_x, 2 * label_y)])
        angle = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
        labels = (
            [(name, 2.5, "bottom"), (rate_text, -2.5, "top")]
            if split_labels
            else [(f"{name} · {rate_text}", 4, "bottom")]
        )
        for label, dy, va in labels:
            ax.annotate(
                label,
                (label_x, label_y),
                xytext=(0, dy),
                textcoords="offset points",
                ha="left",
                va=va,
                color=color,
                fontsize=8.5,
                rotation=angle,
                rotation_mode="anchor",
                zorder=6,
            )
        ax.plot(knee, peak, marker="|", ms=7, mew=1.3, color=color, zorder=5)
        knee_text = f"{knee:,.0f}" if knee >= 1000 else f"{knee:.1f}"
        dx = 7 if split_labels and name == "HBM" else 0
        ax.annotate(
            f"{name} knee\n{knee_text}",
            (knee, peak),
            xytext=(dx, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            linespacing=1.05,
            fontsize=8,
            color=color,
        )


def plot_history_points(ax, rows, intensity, ideal, measured, color, marker, arrows, labels, four_offset):
    x = [r[intensity] for r in rows]
    y = [r[measured] for r in rows]
    paired_points(ax, x, [r[ideal] for r in rows], y, color, marker)
    ax.plot(x, y, color=color, lw=0.9, zorder=2)
    points = {r["history_tokens"]: (r[intensity], r[measured]) for r in rows}
    for start, end in arrows:
        ax.annotate(
            "",
            xy=points[end],
            xytext=points[start],
            zorder=5,
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, mutation_scale=9, shrinkA=1, shrinkB=2),
        )
    for history, label_offset, label in labels:
        ax.annotate(
            label, points[history], xytext=label_offset, textcoords="offset points", fontsize=8, color=color
        )
    annotate_four(ax, *points[4096], color, four_offset)


def label_request_intensities(ax, rows, sol):
    layers, hidden, heads, head_dim = sol.CFG[MODEL]
    width = heads * head_dim
    kv_per_token = sol.kv_bytes(MODEL, 1, 1)
    # Per-user tensor work, summed over all layers. Batch size cancels in F/V.
    pair = 4 * layers * width
    projection = 2 * sol.EMB * hidden + layers * (2 * hidden * 4 * width + 2 * width * hidden)
    head = sol.head_op(1, hidden)["flops"]
    fixed = CANDIDATES * (projection + head + pair) / kv_per_token
    cached = CANDIDATES * pair / kv_per_token
    causal = pair / (2 * kv_per_token)
    recompute = cached + projection / kv_per_token + causal
    for row in rows:
        length = row["history_tokens"]
        assert math.isclose(cached + fixed / length, row["fetch_FLOPs_per_logical_KV_byte"], rel_tol=1e-12)
        assert math.isclose(
            causal * length + recompute + fixed / length,
            row["recompute_FLOPs_per_logical_KV_byte"],
            rel_tol=1e-12,
        )

    ax.text(0, -0.22, "L = history tokens per user", transform=ax.transAxes, va="top", fontsize=9, color=INK)
    for y, label, formula, color in [
        (-0.30, "KV cached (RDMA)", f"I(L) = {cached:g} + {fixed:,g}/L", BLUE),
        (-0.38, "Full recompute", f"I(L) = {causal:g}L + {recompute:,g} + {fixed:,g}/L", RED),
    ]:
        ax.text(0, y, label, transform=ax.transAxes, va="top", fontsize=9.5, color=color)
        ax.text(0.30, y, formula, transform=ax.transAxes, va="top", fontsize=9.5, color=color)


def plot(out, rows, sol):
    fig, ((req, lat), (bw, hbm)) = plt.subplots(2, 2, figsize=(13.8, 9.4))
    fig.subplots_adjust(left=0.073, right=0.975, top=0.816, bottom=0.11, wspace=0.23, hspace=0.68)
    fig.text(
        0.073,
        0.960,
        "Remote KV fetch and full recompute · Model M, batch of four",
        fontsize=18,
        weight="bold",
        color=INK,
        va="top",
    )
    fig.text(
        0.074,
        0.914,
        "Twelve history lengths · 256 candidates per user · H100 SXM, dense BF16 · one NDR link",
        fontsize=10.5,
        color="#475a65",
        va="top",
    )
    handles = [
        Line2D([], [], marker="s", color=BLUE, lw=0, label="CPU-verbs fetch"),
        Line2D([], [], marker="o", color=RED, lw=0, label="Full recompute"),
        Line2D([], [], marker="o", markerfacecolor="white", color=INK, lw=0, label="Modeled SoL"),
        Line2D([], [], marker="o", markersize=4.4, color=INK, lw=0, label="Measured"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.068, 0.893),
        ncol=4,
        frameon=False,
        fontsize=9.2,
        columnspacing=1.4,
        handletextpad=0.2,
    )

    def col(k):
        return [r[k] for r in rows]

    for ax in (req, lat, bw, hbm):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.19, which="major")
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9.2)

    histories = [r["history_tokens"] / 1024 for r in rows]
    four = next(r for r in rows if r["history_tokens"] == 4096)
    lo, hi = upper_bracket(rows)
    for ax in (lat, bw):
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32], ["512", "1k", "2k", "4k", "8k", "16k", "32k"])
        ax.set_xlabel("History tokens per user (1k = 1,024)")
        ax.axvspan(lo["history_tokens"] / 1024, hi["history_tokens"] / 1024, color="#ede8da", zorder=0)

    req.set_title("A   KV SoL · arrows show increasing history", loc="left", fontsize=12, weight="bold")
    req.set(
        xscale="log",
        yscale="log",
        xlabel="Required tensor FLOPs per logical history K/V byte",
        ylabel="End-to-end tensor TFLOP/s",
        xlim=(40, 36000),
        ylim=(1.8, 2160),
    )
    plot_hardware_roofs(req, sol, include_rdma=True)
    hbm.set_title("D   Request SoL per modeled HBM byte", loc="left", fontsize=12, weight="bold")
    hbm.set(
        xscale="log",
        yscale="log",
        xlabel="Required tensor FLOPs per modeled HBM byte",
        ylabel=req.get_ylabel(),
        xlim=(45, 4100),
        ylim=req.get_ylim(),
    )
    plot_hardware_roofs(hbm, sol)
    # Link bytes and HBM bytes differ. Project the wire limit at each fetch workload's own intensity.
    x_wire = col("fetch_FLOPs_per_modeled_HBM_byte")
    y_wire = col("fetch_link_roof_TFLOPs_s")
    hbm.plot(x_wire, y_wire, color=BLUE, ls="--", marker="_", ms=11, lw=1.1, zorder=2.5)
    hbm.annotate(
        f"RDMA limit by history\n{sol.HW['nic'] / 1e9:.3f} GB/s payload",
        (x_wire[0], y_wire[0]),
        xytext=(20, -9),
        textcoords="offset points",
        va="top",
        color=BLUE,
        fontsize=8,
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7),
    )
    for w, color, mark, offset in (("fetch", BLUE, "s", (-6, 17)), ("recompute", RED, "o", (8, -16))):
        intensity = w + "_FLOPs_per_logical_KV_byte"
        ideal, measured = w + "_request_SOL_TFLOPs_s", w + "_request_measured_TFLOPs_s"
        if w == "fetch":
            arrows = [(512, 1024), (2048, 3072)]
            labels = [(512, (5, -11), "512"), (32768, (-7, -12), "32k")]
            hbm_labels = [(512, (0, 7), "512"), (32768, (-7, -13), "32k")]
            hbm_offset = (-22, 6)
        else:
            arrows = [(512, 1024), (6144, 8192), (16384, 24576)]
            labels = [(512, (1, -13), "512"), (1024, (-21, 3), "1k"), (32768, (5, -8), "32k")]
            hbm_labels = [(512, (1, -13), "512"), (32768, (4, -8), "32k")]
            hbm_offset = (8, -15)
        plot_history_points(req, rows, intensity, ideal, measured, color, mark, arrows, labels, offset)
        plot_history_points(
            hbm,
            rows,
            w + "_FLOPs_per_modeled_HBM_byte",
            ideal,
            measured,
            color,
            mark,
            arrows,
            hbm_labels,
            hbm_offset,
        )
    req.set_xticks(
        [50, 100, 300, 1000, 3000, 10000, 30000], ["50", "100", "300", "1,000", "3,000", "10,000", "30,000"]
    )
    req.set_yticks([3, 10, 30, 100, 300, 1000], ["3", "10", "30", "100", "300", "1,000"])
    hbm.set_xticks([50, 100, 300, 1000, 3000], ["50", "100", "300", "1,000", "3,000"])
    hbm.set_yticks(req.get_yticks(), [t.get_text() for t in req.get_yticklabels()])
    hbm.text(
        0.5,
        -0.19,
        r"$I_{\mathrm{HBM}}(L) = I_{\mathrm{KV}}(L)$ × logical KV bytes / modeled HBM bytes",
        transform=hbm.transAxes,
        ha="center",
        va="top",
        color=INK,
        fontsize=9,
    )
    label_request_intensities(req, rows, sol)

    lat.set_title("B   Time to score the same batch", loc="left", fontsize=12, weight="bold")
    for sol_name, meas_name, color, mark in (
        ("fetch_critical_path_SOL_ms", "fetch_host_ms", BLUE, "s"),
        ("recompute_SOL_ms", "recompute_host_ms", RED, "o"),
    ):
        paired_points(lat, histories, col(sol_name), col(meas_name), color, mark, connect_history=True)
    lat.set(yscale="log", ylabel="Whole-request latency (ms)", ylim=(0.24, 205))
    lat.set_yticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
    lat.text(
        0.04,
        0.91,
        "Shading spans the measured crossover bracket",
        transform=lat.transAxes,
        fontsize=8.5,
        color=INK,
    )

    bw.set_title("C   KV fetch bandwidth needed to match recompute", loc="left", fontsize=12, weight="bold")
    bw.axhline(sol.HW["nic"] / 1e9, ls="--", lw=1.5, color=INK)
    bw.text(0.55, 51.6, "NDR peak · 49.685 GB/s", color=INK, fontsize=8.5)
    pcie = sol.HW["pcie"] / 1e9
    bw.axhline(pcie, ls=":", lw=1, color="#687b82")
    bw.text(27, pcie + 1.2, "PCIe ×16 cap", ha="right", color="#556970", fontsize=8.5)
    bw.plot(
        histories,
        col("required_to_tie_GBs"),
        "-o",
        ms=3.5,
        color=RED,
        label="Required · KV bytes / recompute latency",
    )
    bw.plot(
        histories,
        col("end_to_end_effective_GBs"),
        "-s",
        ms=3,
        color=BLUE,
        label="Achieved · KV bytes / fetch latency",
    )
    bw.set(ylabel="Effective fetch bandwidth (GB/s)", ylim=(20, 84))
    bw.legend(loc="lower left", fontsize=8, frameon=True, framealpha=0.92, edgecolor="none")
    annotate_four(
        bw,
        4,
        four["required_to_tie_GBs"],
        RED,
        (8, 9),
        f"4k · {four['required_to_tie_GBs']:.1f} GB/s required",
    )

    for ax in (req, lat, bw, hbm):
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda x, pos: ""))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda x, pos: ""))
    fig.text(
        0.073,
        0.027,
        "A and D show the same whole requests. A counts the logical history KV payload once. "
        "D counts modeled GPU HBM reads and writes, including the incoming RDMA write.",
        color="#475a65",
        fontsize=9,
    )
    save_figure(fig, out, STEM)
    plt.close(fig)


def request_points(rows):
    for r in rows:
        for workflow, tensors, host, sol_time in (
            ("fetch", "cached", "fetch_host_ms", "fetch_critical_path_SOL_ms"),
            ("recompute", "full", "recompute_host_ms", "recompute_SOL_ms"),
        ):
            for sample, time_field in (("SOL", sol_time), ("measured", host)):
                yield dict(
                    model=MODEL,
                    batch_size=BATCH,
                    history_tokens=r["history_tokens"],
                    workflow=workflow,
                    sample=sample,
                    logical_history_KV_bytes=r["kv_bytes"],
                    gemm_FLOPs=r[workflow + "_gemm_FLOPs"],
                    attention_FLOPs=r[workflow + "_attention_FLOPs"],
                    total_tensor_FLOPs=r[tensors + "_tensor_FLOPs"],
                    FLOPs_per_logical_KV_byte=r[workflow + "_FLOPs_per_logical_KV_byte"],
                    request_modeled_HBM_bytes=r[workflow + "_request_modeled_HBM_bytes"],
                    FLOPs_per_modeled_HBM_byte=r[workflow + "_FLOPs_per_modeled_HBM_byte"],
                    whole_request_ms=r[time_field],
                    request_TFLOPs_s=r[workflow + "_request_" + sample + "_TFLOPs_s"],
                )


WORKLOAD_REFERENCE_MS = 0.1


def workload_intensity_axis(ax, hbm):
    ticks = [60, 100, 200, 500, 1000, 2000, 4000] if hbm else [150, 300, 1000, 3000, 10000, 30000]
    basis = "modeled HBM byte" if hbm else "logical history KV byte"
    ax.set(
        xscale="log", xlim=(60, 4700) if hbm else (110, 36000), xlabel="Required tensor FLOPs per " + basis
    )
    ax.set_xticks(ticks, [f"{v:,}" for v in ticks])


def plot_hbm_wire_limits(ax, rows, sol, cases, strength, *, show_recompute):
    # The wire limit at each HBM intensity uses the history KV payload V.
    # The recompute branch uses the same V and expresses the wire time in recompute-equivalent TFLOP/s.
    peak = sol.HW["tensor"] / 1e12
    styles = [(c["bandwidth"], c["color"], c["style"]) for c in cases] or [(sol.HW["nic"], BLUE, "--")]
    for bw, color, style in styles:
        ink = tone(color, strength)
        for w in ("fetch", "recompute") if show_recompute else ("fetch",):
            x = [r[w + "_FLOPs_per_modeled_HBM_byte"] for r in rows]
            y = [min(peak, r[w + "_FLOPs_per_logical_KV_byte"] * bw / 1e12) for r in rows]
            width, tick, edge = (0.8, 5, 0.7) if w == "recompute" else (1.6, 7.5, None)
            ax.plot(x, y, color=ink, ls=style, lw=width, marker="_", ms=tick, mew=edge, zorder=2.8)


def fetch_rate_inset(rate, rows):
    ax = rate.inset_axes([0.498, 0.055, 0.488, 0.323], zorder=8)
    x = [r["fetch_FLOPs_per_modeled_HBM_byte"] for r in rows]
    ax.set(xscale="log", yscale="log", xlim=(131.5, 238), ylim=(13.35, 79))
    ax.set_xticks([135, 160, 185, 210, 235], ["135", "160", "185", "210", "235"])
    ax.set_yticks([14, 20, 30, 50, 75], ["14", "20", "30", "50", "75"])
    ax.minorticks_off()
    ax.tick_params(length=1.4, pad=1, width=0.4, labelsize=4.6, colors=INK)
    ax.set_xlabel("Tensor FLOPs per modeled HBM byte", fontsize=4.8, color=INK, labelpad=1)
    ax.set_ylabel("Tensor rate (TFLOP/s)", fontsize=4.8, color=INK, labelpad=1.2)
    ax.grid(axis="y", alpha=0.17, lw=0.55)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#a2b1b8")
        spine.set_linewidth(0.6)

    series = (
        ("fetch_movement_SOL_TFLOPs_s", "#176e5a", "-", "o", "white", 1.0, 0.72),
        ("fetch_request_SOL_TFLOPs_s", "#604875", (0, (4, 3)), "+", "none", 0.8, 0.52),
        ("fetch_request_measured_TFLOPs_s", BLUE, "-", "s", BLUE, 0.6, 0.4),
    )
    for field, color, style, marker, fill, size, width in series:
        ax.plot(
            x,
            [r[field] for r in rows],
            color=color,
            ls=style,
            lw=width,
            marker=marker,
            ms=size,
            mfc=fill,
            mew=0.28,
        )


def workload_panel(rate, ruler, rows, sol, focus, transfer_roofs=(), *, hbm=False):
    """Use identical coordinates in every view. Only the highlighted quantities change."""
    work = rate.twinx()
    compare = focus == "latency"
    strength_rate = 0.16 if focus == "work" else (0.38 if compare else 1)
    strength_work = 0.16 if focus == "rate" else (0.38 if compare else 1)
    strength_roof = 0.15 if focus in ("work", "latency") else 1
    strength_gap = 1 if focus in ("all", "latency") else 0.13
    reference_ms = WORKLOAD_REFERENCE_MS
    bracket = upper_bracket(rows)
    matched = [r["history_tokens"] for r in bracket]
    workload_intensity_axis(rate, hbm)
    rate.set(yscale="log", ylim=(1.5, 1.4e6), ylabel="End-to-end tensor rate (TFLOP/s)")
    # At equal screen height F = R * reference_s, so each decade of upward gap multiplies time by ten.
    reference_s = reference_ms / 1000
    work_limits = [r * reference_s for r in rate.get_ylim()]
    work.set(yscale="log", ylim=work_limits, ylabel="Total tensor work (TFLOP per request)")
    rate.set_yticks([3, 10, 30, 100, 300, 1000], ["3", "10", "30", "100", "300", "1,000"])
    work.set_yticks([0.1, 0.3, 1, 3, 10, 30, 100], ["0.1", "0.3", "1", "3", "10", "30", "100"])
    rate.spines[["top", "right"]].set_visible(False)
    work.spines[["top", "left", "bottom"]].set_visible(False)
    rate.grid(axis="y", alpha=0.14)
    for r in (1e4, 1e5, 1e6):
        rate.axhline(r, color="#808080", lw=0.65, alpha=0.14, zorder=0)
    rate.set_axisbelow(True)
    for axis, strength in ((rate, strength_rate), (work, strength_work)):
        axis.tick_params(axis="y", which="both", colors=tone(INK, strength))
        axis.yaxis.label.set_color(tone(INK, strength))
    plot_hardware_roofs(
        rate, sol, include_rdma=not (hbm or transfer_roofs), split_labels=True, strength=strength_roof
    )
    if hbm:
        plot_hbm_wire_limits(
            rate, rows, sol, transfer_roofs, 1 if transfer_roofs else strength_roof, show_recompute=compare
        )
        if focus == "rate":
            color = "#176e5a"
            x = [r["fetch_FLOPs_per_modeled_HBM_byte"] for r in rows]
            y = [r["fetch_movement_SOL_TFLOPs_s"] for r in rows]
            indices = [i for i, r in enumerate(rows) if r["history_tokens"] in (512, 4096, 32768)]
            rate.plot(
                x, y, color=color, lw=1.2, marker="o", markevery=indices, ms=7, mfc="none", mew=1, zorder=5.2
            )
            fetch_rate_inset(rate, rows)
    elif transfer_roofs:
        left, right = rate.get_xlim()
        peak = sol.HW["tensor"] / 1e12
        # All transfer roofs share the horizontal dense BF16 segment after their knees.
        first_knee = sol.HW["tensor"] / max(case["bandwidth"] for case in transfer_roofs)
        rate.plot([first_knee, right], [peak, peak], color=INK, lw=1.2, zorder=2.4)
        for case in transfer_roofs:
            bw = case["bandwidth"]
            knee = sol.HW["tensor"] / bw
            rate.plot(
                [left, knee],
                [left * bw / 1e12, peak],
                ls=case["style"],
                color=case["color"],
                lw=1.8,
                zorder=2.5,
            )
            rate.plot(
                knee, peak, marker=case["marker"], ms=5.6, mec=case["color"], mfc="white", mew=1.35, zorder=5
            )

    for w, prefix, label, color, marker in (
        ("fetch", "cached", "KV RDMA fetch", BLUE, "s"),
        ("recompute", "full", "Full recompute", RED, "o"),
    ):
        intensity = "_FLOPs_per_modeled_HBM_byte" if hbm else "_FLOPs_per_logical_KV_byte"
        x = [r[w + intensity] for r in rows]
        f = [r[prefix + "_tensor_FLOPs"] / 1e12 for r in rows]
        measured = [r[w + "_request_measured_TFLOPs_s"] for r in rows]
        ideal = [r[w + "_request_SOL_TFLOPs_s"] for r in rows]
        rate_color, work_color = tone(color, strength_rate), tone(color, strength_work)
        rate.plot(x, measured, color=rate_color, lw=1)
        paired_points(
            rate,
            x,
            ideal,
            measured,
            rate_color,
            marker,
            sol_size=23,
            sol_lw=0.9,
            measured_color=color if transfer_roofs else None,
        )
        work.plot(x, f, ls="--", lw=1, marker="D", ms=4.8, mec="white", mew=0.45, color=work_color)
        label_offsets = (
            {512: (6, 5), 4096: (6, 6), 32768: (-6, 3)}
            if w == "fetch"
            else {512: (-5, -10), 1024: (-7, 3), 4096: (8, -6), 32768: (6, -6)}
        )
        if compare:
            label_offsets = (
                {512: (6, 5), 32768: (-7, 5)} if w == "fetch" else {512: (-15, -4), 32768: (6, -4)}
            )
        if hbm:
            if w == "fetch":
                label_offsets[512] = (5, -17)
            else:
                label_offsets[512] = (-4, 6) if compare else (6, -5)
        rate_offsets = (
            {512: (5, -11), 4096: (-6, -12), 32768: (-6, -12)}
            if w == "fetch"
            else {512: (-12, -12), 4096: (5, 5), 32768: (4, -10)}
        )
        if hbm and focus == "rate" and w == "recompute":
            rate_offsets[512] = (-18, -2)
            rate_offsets[32768] = (5, 2)
        for row, xi, fi, ri in zip(rows, x, f, measured):
            history = row["history_tokens"]
            selected = compare and history in matched
            four = history == 4096 and not compare
            if compare:
                style = "--" if history == matched[1] else "-"
                width, alpha = (2.1, 0.95) if selected else (1.85, 0.90)
            else:
                style = "--" if four else ":"
                width = 1.2 if four else 0.6
                alpha = strength_gap * (0.70 if four else 0.24)
            guide = ConnectionPatch(
                (xi, fi),
                (xi, ri),
                work.transData,
                rate.transData,
                ls=style,
                lw=width,
                color=color,
                alpha=alpha,
                zorder=2,
            )
            rate.add_artist(guide)
            if selected:
                rate.scatter([xi], [ri], marker=marker, color=color, s=22, lw=0, zorder=5)
                work.scatter([xi], [fi], marker="D", color=color, s=26, edgecolors="white", lw=0.5, zorder=5)
                # The two blue intensities are close. Label the pair on opposite sides of the stems.
                dx = -5 if (w == "fetch") == (history == matched[1]) else 5
                work.annotate(
                    f"{history // 1024}k",
                    (xi, fi),
                    xytext=(dx, 6),
                    textcoords="offset points",
                    ha="right" if dx < 0 else "left",
                    color=color,
                    weight="bold",
                    fontsize=8.5,
                )
            if history in label_offsets:
                tag = "512" if history == 512 else f"{history // 1024}k"
                offset = label_offsets[history]
                work.annotate(
                    tag,
                    (xi, fi),
                    xytext=offset,
                    textcoords="offset points",
                    color=color if compare else work_color,
                    ha="right" if offset[0] < 0 else "left",
                    fontsize=8.5,
                    weight="bold" if four else "normal",
                )
                if focus == "rate" and history in rate_offsets:
                    rate.annotate(
                        tag,
                        (xi, ri),
                        xytext=rate_offsets[history],
                        textcoords="offset points",
                        color=color,
                        fontsize=8,
                        weight="bold" if four else "normal",
                    )
                if four:
                    mid = math.sqrt(ri * fi / reference_s)
                    rate.annotate(
                        f"{1000 * fi / ri:.2f} ms",
                        (xi, mid),
                        xytext=(5, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=8.5,
                        weight="bold",
                        color=tone(color, strength_gap),
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
                    )
        # One arrow brackets each workflow's intensity range and shows the net direction with history.
        start, end = (max(x), min(x)) if w == "fetch" else (min(x), max(x))
        trans = rate.get_xaxis_transform()
        rate.annotate(
            "",
            (end, 1.025),
            (start, 1.025),
            xycoords=trans,
            annotation_clip=False,
            arrowprops=dict(arrowstyle="-|>", lw=1.5, color=color, shrinkA=0, shrinkB=0),
        )
        rate.text(
            math.sqrt(start * end),
            1.046,
            label,
            transform=trans,
            ha="center",
            va="bottom",
            weight="bold",
            color=color,
            fontsize=10,
        )

    # The ruler and the main plotting area use the same log scale and physical height.
    ruler.set(yscale="log", xlim=(0, 1), ylim=rate.get_ylim())
    ruler.set_axis_off()
    base = next(r["fetch_request_measured_TFLOPs_s"] for r in rows if r["history_tokens"] == 4096)
    ink = tone(INK, strength_gap)
    ruler.text(
        0.03,
        0.87,
        "Matched gaps" if compare else "Latency gap",
        transform=ruler.transAxes,
        fontsize=9.5,
        weight="bold",
        color=ink,
    )
    ruler.plot([0.08, 0.08], [base, base * 300 / reference_ms], lw=1, color=ink)
    for ms in (0.1, 0.3, 1, 3, 10, 30, 100, 300):
        y = base * ms / reference_ms
        ruler.plot([0.08, 0.15], [y, y], color=ink, lw=0.75)
        label = f"{ms:g}" if compare else f"{ms:g} ms"
        ruler.text(0.18, y, label, color=ink, fontsize=8, va="center")
    if compare:
        # Translate each measured span to the same baseline without changing its height in pixels.
        ruler.text(0.03, 0.81, "milliseconds", transform=ruler.transAxes, fontsize=8, color=INK)
        for j, row in enumerate(bracket):
            x0 = 0.60 + j * 0.29
            for dx, w, c in ((-0.048, "fetch", BLUE), (0.048, "recompute", RED)):
                y = base * row[w + "_host_ms"] / reference_ms
                ruler.plot([x0 + dx, x0 + dx], [base, y], color=c, lw=1.8, ls="-" if j == 0 else "--")
                ruler.plot(x0 + dx, y, marker="_", color=c, ms=4.4, mew=1.1)
            ruler.text(
                x0,
                base * 0.62,
                f"{row['history_tokens'] // 1024}k",
                ha="center",
                va="top",
                color=INK,
                fontsize=8,
            )


def workload_legend(fig, xy):
    handles = [
        Line2D([], [], marker="o", lw=0, ms=4.2, color=INK, label="Measured rate · left"),
        Line2D([], [], marker="o", lw=0, ms=4.8, color=INK, mfc="white", label="Modeled SoL rate · left"),
        Line2D([], [], marker="D", ls="--", ms=4.8, lw=1, color=INK, label="Total tensor work · right"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=xy,
        ncol=3,
        frameon=False,
        handletextpad=0.5,
        columnspacing=1.8,
        fontsize=10,
    )


def hbm_grid_rows(study, rows, sol):
    traces = {
        int(t["L"]): int(t["tile_rows"])
        for t in read_slice(study / "timelines_us.csv")
        if t["mode"] == "verbs.t4s.tile"
    }
    with (study / "symbols.csv").open() as stream:
        symbols = {r["symbol_id"]: r["demangled"] for r in csv.DictReader(stream)}
    key_tiles = {}
    with (study / "kernels.csv").open() as stream:
        for r in csv.DictReader(stream):
            if (r["model"], r["B"], r["mode"], r["category"]) != (
                MODEL,
                str(BATCH),
                "verbs.t4s.tile",
                "HSTU attention",
            ):
                continue
            shape = re.search(
                r"Hstu_fwd_kernel_traits<\(int\)\d+, \(int\)\d+, \(int\)(\d+)", symbols[r["symbol_id"]]
            )
            if not shape:
                raise ValueError(f"Missing attention key tile in symbol {r['symbol_id']}")
            history, tile = int(r["L"]), int(shape.group(1))
            if key_tiles.setdefault(history, tile) != tile:
                raise ValueError(f"Inconsistent attention key tiles at history {history}")
    result = []
    for row in rows:
        h = row["history_tokens"]
        schedule = dict(rows=traces[h], attention_tile_rows=key_tiles[h], share_ingress_hbm=True)
        seconds, _ = sol.sol_fetch(MODEL, BATCH, h, **schedule)
        move_seconds, _ = sol.sol_fetch(MODEL, BATCH, h, movement_only=True, **schedule)
        result.append(
            dict(
                row,
                fetch_schedule=schedule,
                fetch_critical_path_SOL_ms=seconds * 1000,
                fetch_request_SOL_TFLOPs_s=row["cached_tensor_FLOPs"] / seconds / 1e12,
                fetch_movement_SOL_ms=move_seconds * 1000,
                fetch_movement_SOL_GBs=row["fetch_request_modeled_HBM_bytes"] / move_seconds / 1e9,
                fetch_movement_SOL_TFLOPs_s=row["cached_tensor_FLOPs"] / move_seconds / 1e12,
            )
        )
    return result


def batch_workloads(rows, sol, *, hbm=False):
    points = []
    for batch in (1, BATCH, 16):
        for row in rows:
            history = row["history_tokens"]
            kv = sol.kv_bytes(MODEL, batch, history)
            for workflow, ops in (("fetch", sol.ops_fetch), ("recompute", sol.ops_recompute)):
                operators = ops(MODEL, batch, history, CANDIDATES)
                flops = sum(op["flops"] for op in operators)
                point = dict(
                    batch=batch,
                    history_tokens=history,
                    workflow=workflow,
                    kv_bytes=kv,
                    tensor_FLOPs=flops,
                    intensity=flops / kv,
                )
                if hbm:
                    traffic = sum(op["hbm"] for op in operators) + (kv if workflow == "fetch" else 0)
                    point.update(modeled_HBM_bytes=traffic, intensity=flops / traffic)
                points.append(point)
    return points


def bandwidth_scenarios(rows, sol):
    # The measured-minus-modeled residual is retained separately for each history.
    scenarios = []
    current = sol.HW["nic"]
    for bandwidth, basis, color, marker, style in (
        (current, "Measured", BLUE, "o", "--"),
        (57e9, "Projected", "#128078", "^", None),
        (sol.HW["pcie"], "PCIe ceiling", "#9a6721", "s", "-"),
        (2 * current, "Wider ingress", "#735c98", "D", "-."),
    ):
        points = []
        upper = None
        for row in rows:
            h = row["history_tokens"]
            fetch = row["fetch_host_ms"]
            if bandwidth != current:
                model_ms = (
                    1000
                    * sol.sol_fetch(MODEL, BATCH, h, payload_bw=bandwidth, **row.get("fetch_schedule", {}))[0]
                )
                fetch += model_ms - row["fetch_critical_path_SOL_ms"]
            rec = row["recompute_host_ms"]
            delta = fetch - rec
            if points:
                prev = points[-1]
                a, b = prev["delta_ms"], delta
                if a > 0 and b <= 0:
                    upper = prev["history_tokens"] + (h - prev["history_tokens"]) * a / (a - b)
            points.append(
                dict(
                    payload_GBs=bandwidth / 1e9,
                    basis=basis,
                    knee_FLOPs_per_byte=sol.HW["tensor"] / bandwidth,
                    history_tokens=h,
                    fetch_ms=fetch,
                    recompute_measured_ms=rec,
                    delta_ms=delta,
                )
            )
        scenarios.append(
            dict(
                bandwidth=bandwidth,
                basis=basis,
                color=color,
                marker=marker,
                points=points,
                style=style,
                upper=upper,
            )
        )
    return scenarios


def plot_batch_workloads(ax, points, *, hbm=False):
    workload_intensity_axis(ax, hbm)
    ax.set(yscale="log", ylim=(0.00015, 500), ylabel="Total tensor work (TFLOP per batch)")
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_yticks(
        [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300],
        ["0.01", "0.03", "0.1", "0.3", "1", "3", "10", "30", "100", "300"],
    )
    ax.spines[["left", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.16)
    for workflow, color, label in (("fetch", BLUE, "KV RDMA fetch"), ("recompute", RED, "Full recompute")):
        for batch, style in ((1, ":"), (4, "--"), (16, "-")):
            group = [p for p in points if p["workflow"] == workflow and p["batch"] == batch]
            x = [p["intensity"] for p in group]
            y = [p["tensor_FLOPs"] / 1e12 for p in group]
            ink = tone(color, 0.52 if batch == 4 else 1)
            ax.plot(
                x,
                y,
                ls=style,
                color=ink,
                lw=1.25,
                marker="D",
                ms=4.0,
                mfc="white" if batch == 1 else ink,
                mew=0.7,
            )
            # Label the widely spaced right ends of the three batch curves.
            i = 0 if workflow == "fetch" else -1
            endpoint = (" · 512" if workflow == "fetch" else " · 32k") if batch == 4 else ""
            below_curve = hbm and workflow == "fetch"
            ax.annotate(
                f"B={batch}{endpoint}",
                (x[i], y[i]),
                xytext=(-2, -9) if below_curve else (6, 0),
                textcoords="offset points",
                fontsize=8.5,
                ha="right" if below_curve else "left",
                va="center",
                color=ink,
            )
            if batch == 4:
                j, tag = (-1, "32k") if workflow == "fetch" else (0, "512")
                ax.annotate(
                    tag,
                    (x[j], y[j]),
                    xytext=(-7, 0),
                    textcoords="offset points",
                    fontsize=8.5,
                    ha="right",
                    va="center",
                    color=color,
                )
        first, last = (max(x), min(x)) if workflow == "fetch" else (min(x), max(x))
        trans = ax.get_xaxis_transform()
        ax.annotate(
            "",
            (last, 1.025),
            (first, 1.025),
            xycoords=trans,
            annotation_clip=False,
            arrowprops=dict(arrowstyle="-|>", lw=1.5, color=color, shrinkA=0, shrinkB=0),
        )
        ax.text(
            math.sqrt(first * last),
            1.046,
            label,
            transform=trans,
            ha="center",
            va="bottom",
            weight="bold",
            color=color,
            fontsize=10,
        )
    batch_note = (
        "Work scales with batch size. Each fused operator reads its weights once per batch.\n"
        "Amortizing those reads increases HBM intensity, especially at short histories."
        if hbm
        else "At fixed history, work and KV bytes both scale with batch size.\n"
        "Intensity stays fixed. Each step from B=1 to 4 to 16 multiplies work by four."
    )
    ax.text(0.035, 0.075, batch_note, transform=ax.transAxes, fontsize=9, color=INK, linespacing=1.45)


def plot_workload_grid(out, rows, sol, *, hbm=False):
    stem = STEM + "-hbm" if hbm else STEM
    workloads = batch_workloads(rows, sol, hbm=hbm)
    scenarios = bandwidth_scenarios(rows, sol)
    sensitivity = [p.copy() for case in scenarios for p in case["points"]]
    tables = [("batch-work", workloads), ("bandwidth-sensitivity", sensitivity)]
    if hbm:
        for pt in sensitivity:
            pt["knee_FLOPs_per_logical_KV_byte"] = pt.pop("knee_FLOPs_per_byte")
        points = list(request_points(rows))
        by_history = {r["history_tokens"]: r for r in rows}
        for pt in points:
            row = by_history[pt["history_tokens"]]
            schedule = row["fetch_schedule"]
            pt.update(
                RDMA_payload_bytes=pt["logical_history_KV_bytes"] if pt["workflow"] == "fetch" else 0,
                attention_key_tile_rows=schedule["attention_tile_rows"] if pt["workflow"] == "fetch" else "",
                publication_rows=schedule["rows"] if pt["workflow"] == "fetch" else "",
                wire_equivalent_roof_TFLOPs_s=min(
                    sol.HW["tensor"] / 1e12, pt["FLOPs_per_logical_KV_byte"] * sol.HW["nic"] / 1e12
                ),
            )
            for field in ("fetch_movement_SOL_ms", "fetch_movement_SOL_GBs", "fetch_movement_SOL_TFLOPs_s"):
                pt[field] = row[field] if (pt["workflow"], pt["sample"]) == ("fetch", "SOL") else ""
        tables.append(("grid-points", points))
    for suffix, records in tables:
        with (out / (stem + "-" + suffix + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)

    fig = plt.figure(figsize=(19.5, 20.8))
    grid = fig.add_gridspec(3, 2, left=0.052, right=0.981, bottom=0.139, top=0.891, hspace=0.58, wspace=0.15)
    grid_title = (
        "Request roofline per modeled HBM byte" if hbm else "KV roofline, workload and request latency"
    )
    fig.text(0.052, 0.976, grid_title, fontsize=21, weight="bold", color=INK)
    fig.text(
        0.053,
        0.957,
        "Model M  ·  256 candidates per user  ·  512 to 32,768 history tokens per user"
        "  ·  B=4 in A–D and F  ·  B=1, 4 and 16 in E",
        fontsize=11,
        color="#475a65",
    )
    workload_legend(fig, (0.047, 0.948))
    if hbm:
        fig.text(
            0.549,
            0.940,
            "Blue dashes in A–D show the ideal KV transfer at 49.685 GB/s.",
            color=BLUE,
            fontsize=9.5,
        )
        fig.text(
            0.549,
            0.927,
            "D and F also express wire time in recompute TFLOP/s.",
            color="#596a75",
            fontsize=9.5,
        )
    transfer_roofs = [case for case in scenarios if case["style"] is not None]
    modes = [
        (0, "all", "A   Full roofline"),
        (1, "rate", "B   End-to-end tensor rate"),
        (2, "work", "C   Total tensor workload"),
        (3, "latency", "D   Measured latency at the crossover"),
        (5, "latency", "F   RDMA bandwidth and the history crossover"),
    ]
    for cell, focus, title in modes:
        area = grid[cell].get_position(fig)
        rate = fig.add_axes([area.x0, area.y0, area.width * 0.78, area.height])
        ruler = fig.add_axes([area.x0 + 0.884 * area.width, area.y0, area.width * 0.116, area.height])
        workload_panel(rate, ruler, rows, sol, focus, transfer_roofs if cell == 5 else (), hbm=hbm)
        fig.text(area.x0, area.y1 + 0.021, title, fontsize=13, weight="bold", color=INK)

    below_d = grid[3].get_position(fig).y0
    fig.text(0.052, below_d - 0.041, "Reading the vertical gap", fontsize=11, weight="bold", color=INK)
    fig.text(
        0.052,
        below_d - 0.056,
        "From rate marker to workload diamond, one decade of height multiplies latency by ten.",
        fontsize=9.5,
        color=INK,
    )
    fig.text(
        0.052,
        below_d - 0.070,
        "Zero gap = 0.1 ms. In D, each measured pair is also shown from a common baseline.",
        fontsize=9.5,
        color="#475a65",
    )
    # D's measured comparison uses the same two histories on each workflow.
    x = grid[3].get_position(fig).x0
    columns = (x, x + 0.074, x + 0.145, x + 0.242)
    for xx, title in zip(columns, ("History", "RDMA fetch", "Full recompute", "Fetch − recompute")):
        fig.text(xx, below_d - 0.041, title, fontsize=10, weight="bold", color=INK)
    for yy, row in zip((below_d - 0.056, below_d - 0.070), upper_bracket(rows)):
        fetch, rec = row["fetch_host_ms"], row["recompute_host_ms"]
        vals = (f"{row['history_tokens']:,}", f"{fetch:.2f} ms", f"{rec:.2f} ms", f"{fetch - rec:+.2f} ms")
        for xx, value, c in zip(columns, vals, (INK, BLUE, RED, INK)):
            fig.text(xx, yy, value, fontsize=10, color=c)

    area = grid[4].get_position(fig)
    batch_ax = fig.add_axes([area.x0, area.y0, area.width * 0.78, area.height])
    plot_batch_workloads(batch_ax, workloads, hbm=hbm)
    fig.text(
        area.x0, area.y1 + 0.021, "E   Tensor workload by batch size", fontsize=13, weight="bold", color=INK
    )
    fig.text(
        area.x0,
        0.091,
        "Tensor work at 4,096 history tokens per user",
        fontsize=10.5,
        weight="bold",
        color=INK,
    )
    for xx, label in zip((0.052, 0.155, 0.221, 0.287), ("TFLOP per batch", "B=1", "B=4", "B=16")):
        fig.text(xx, 0.076, label, fontsize=9.5, weight="bold", color=INK)
    for yy, wf, label, c in (
        (0.062, "fetch", "KV RDMA fetch", BLUE),
        (0.048, "recompute", "Full recompute", RED),
    ):
        fig.text(0.052, yy, label, fontsize=9.5, color=c)
        example = [p for p in workloads if p["history_tokens"] == 4096 and p["workflow"] == wf]
        for xx, p in zip((0.155, 0.221, 0.287), example):
            fig.text(xx, yy, f"{p['tensor_FLOPs'] / 1e12:.3f}", fontsize=9.5, color=c)
    if hbm:
        key_tiles = sorted({r["fetch_schedule"]["attention_tile_rows"] for r in rows})
        tile_text = "/".join(map(str, key_tiles))
        fig.text(
            0.052,
            0.030,
            "Open markers use the maximum resource time within each fused operator.",
            fontsize=9,
            color=INK,
        )
        fig.text(
            0.052,
            0.016,
            f"Fetch schedules {tile_text}-row key tiles as each traced KV group becomes ready.",
            fontsize=9,
            color=INK,
        )

    area = grid[5].get_position(fig)
    columns = [area.x0 + area.width * f for f in (0.060, 0.393, 0.579, 0.786)]
    for xx, label in zip(
        columns,
        (
            "Transfer roof (GB/s)",
            "Wire time at 4k" if hbm else "Knee (FLOPs/B)",
            "Recompute below",
            "Upper crossover",
        ),
    ):
        fig.text(xx, 0.091, label, fontsize=9.2, weight="bold", color=INK)
    peak_rate = sol.HW["tensor"] / 1e12
    for i, case in enumerate(transfer_roofs):
        yy = 0.076 - i * 0.014
        bw = case["bandwidth"] / 1e9
        below = sum(
            r["recompute_request_measured_TFLOPs_s"]
            < min(peak_rate, r["recompute_FLOPs_per_logical_KV_byte"] * bw / 1000)
            for r in rows
        )
        start, end = area.x0, columns[0] - 0.005
        fig.add_artist(
            Line2D(
                [start, (start + end) / 2, end],
                [yy + 0.002] * 3,
                transform=fig.transFigure,
                ls=case["style"],
                color=case["color"],
                lw=1.8,
                marker=case["marker"],
                ms=4.8,
                mfc="white",
                markevery=[1],
            )
        )
        name = "Current RDMA" if i == 0 else case["basis"]
        tie = f"{case['upper']:,.0f} tokens" if case["upper"] is not None else "Fetch wins all 12"
        second = (
            f"{sol.kv_bytes(MODEL, BATCH, 4096) / case['bandwidth'] * 1000:.3f} ms"
            if hbm
            else f"{sol.HW['tensor'] / case['bandwidth']:,.0f}"
        )
        for xx, value in zip(columns, (f"{name} · {bw:.3f}", second, f"{below} / {len(rows)}", tie)):
            fig.text(xx, yy, value, fontsize=9.2, color=case["color"])
    limiting = max(rows, key=lambda r: r["required_to_tie_GBs"])
    fig.text(
        area.x0,
        0.030,
        f"The highest one-pass requirement is {limiting['required_to_tie_GBs']:.3f} GB/s "
        f"at {limiting['history_tokens']:,} history tokens.",
        fontsize=9,
        color=INK,
    )
    fig.text(
        area.x0,
        0.016,
        "Gaps are measured on the current link. Higher-bandwidth crossovers are projections.",
        fontsize=9,
        color=INK,
    )
    save_figure(fig, out, stem + "-workload-grid")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    report = Path(__file__).resolve().parents[2] / "results/bf16/c256/roofline"
    parser.add_argument("--data", type=Path, default=report / "data")
    parser.add_argument("--out", type=Path, default=report / "figures")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import sol

    study, out = args.data, args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = make_rows(study, sol)
    plot_workload_grid(out, hbm_grid_rows(study, rows, sol), sol, hbm=True)
    with (out / (STEM + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (out / (STEM + "-points.csv")).open("w", newline="") as f:
        points = list(request_points(rows))
        writer = csv.DictWriter(f, fieldnames=points[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    plot(out, rows, sol)
    plot_workload_grid(out, rows, sol)
    print(len(rows), "measured shapes; model-only upper crossover:", sol.breakeven_sol(MODEL, BATCH))


if __name__ == "__main__":
    main()
