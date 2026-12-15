"""Collect one fixed shape, either a stock anchor, timing controls, or per-SM traces."""
import argparse
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import socket
import sys

import torch

from patch_kernel import MAGIC, WIDTH, decode_rows


ROOT = Path(__file__).resolve().parent
CAMPAIGN = Path(os.environ["PHYSICAL_RUN"])
MODEL = os.environ["WAIT_MODEL"]
RUN = CAMPAIGN / MODEL
SOURCE = CAMPAIGN / "source"
POC = Path(os.environ["HPOC_MEASURED_POC"])
sys.path[:0] = [str(SOURCE / "bench"), str(SOURCE), str(POC / "build/ext_v20")]
import grid
import p2


class LayerTracer(grid._Tracer):
    """The original four-word trace reports layer span without per-tile timestamp writes."""
    def clear_physical(self):
        pass

    def read_physical(self, gt, epoch_ns):
        return []


class PhysicalTracer(grid._Tracer):
    def __init__(self, extension, cfg, dev):
        super().__init__(extension, cfg, dev)
        self.attn = torch.zeros((cfg.layers, WIDTH), device=dev, dtype=torch.int64)
        self.attn[0, 4] = MAGIC
        self.heads = cfg.heads
        self.history_blocks = 4096 // (128 if cfg.head_dim == 128 else 64)

    def begin(self, src):
        # Preserve stock per-layer marker reset and mark only L1 for extended instrumentation.
        self.attn[:, :4].copy_(self.attn0)
        if src is not None and hasattr(src, "trace_reset"):
            src.trace_reset()
        self.E.stamp(self.g[0:1])

    def clear_physical(self):
        self.attn[0, 5:].zero_()

    def read_physical(self, gt, epoch_ns):
        row = self.attn[0].tolist()
        # Retain the device trace even if an offline decoder needs to be revised.
        # The host synchronization and this copy occur after the replay is timed.
        raw = RUN / f"trace-{os.getpid()}-{epoch_ns}.json.gz"
        with gzip.open(raw, "wt", compresslevel=2) as stream:
            json.dump(dict(epoch_ns=epoch_ns, words=row), stream)
        try:
            return decode_rows(row, gt, self.heads, self.history_blocks)
        except ValueError as error:
            print(f"Retained {raw.name} for offline decoding: {error}", flush=True)
            return []


def read_json(path):
    return json.loads(path.read_text())


def run_fixed(a, rank, world, extra, gpus=None):
    if (rank, world) != (0, 1):
        raise RuntimeError("Expected one inference GPU.")
    cfg = grid.CONFIGS[MODEL]
    torch.manual_seed(19231)
    model = grid.HSTU(cfg)
    model.attn_dispatch = torch.zeros(cfg.layers, dtype=torch.int64, device="cuda")
    model.trace_stamp = a.ext.stamp
    head = model.head

    def hold_output(x):
        model.probe_output = head(x)
        return model.probe_output

    model.head = hold_output
    dev = torch.cuda.get_device_properties(0)
    trials = ([(1, "tile")] if kind == "anchor"
              else [(1, "layer"), (1, "tile"), (2, "tile"), (2, "layer")])
    for block, arm in trials:
        def make(conf):
            src = extra[a.label](conf)
            src.whole_history_gate = arm == "layer"
            src.v.set_spin(True)
            src.v.set_inline_post(True)
            return src

        a.timeline = 0 if kind == "anchor" else 4
        torch.manual_seed(100000 + 4096)
        with torch.inference_mode():
            row = grid.run_cell(model, cfg, "verbs.t4s.tile", [4096], [256],
                                a, {"verbs.t4s.tile": make})
        if row["check_bad_words"] or row["score_count"] != 256 * cfg.mlp[-1] or row["bytes"] != cfg.layers * 4096 * cfg.kv_tok_bytes:
            raise RuntimeError("KV, output count, or transfer size mismatch.")
        trace = row.pop("timeline", [])
        if len(trace) != a.timeline:
            raise RuntimeError("Incomplete traced replay count.")
        if kind != "anchor":
            reference = read_json(RUN / "anchor-stock.json")["score_sha256"]
            if row["score_sha256"] != reference:
                raise RuntimeError("Untraced score differs from stock anchor.")
            if trace and row["calibration"]["fixed_score_sha256"] != reference:
                raise RuntimeError("Instrumented graph score differs from stock anchor.")
        for replay in trace:
            if len(replay["ctas"]) != (2 * cfg.heads if kind == "physical" else 0) or len(replay["attn"]) != cfg.layers:
                raise RuntimeError("Incomplete CTA or attention-layer coverage.")
            steps = [(s, t) for l, s, t in replay["cpu"]["ev"] if l == 0]
            if (not steps or steps[-1][0] != 32 or steps[0][0] < 1
                    or any(a >= b or t > u for (a,t),(b,u) in zip(steps,steps[1:]))):
                raise RuntimeError(f"Unusable first-layer KV publication events: {steps}")
        meta = dict(model=MODEL, batch=1, history=4096, candidates=256, arm=arm, block=block,
                    kind=kind, trace=trace, geometry=dict(heads=cfg.heads, query_blocks=2,
                    kv_rows_per_block=128 if cfg.head_dim == 128 else 64, delivery_rows=128, delivery_steps=32, traced_layer=0),
                    node=socket.gethostname(), gpu=str(dev.uuid), sm_count=dev.multi_processor_count,
                    slurm_job=os.environ["SLURM_JOB_ID"],
                    build_sha256=hashlib.sha256(library.read_bytes()).hexdigest())
        label = "anchor-stock" if kind == "anchor" else f"{kind}-{arm}-{block}"
        target = RUN / (label + ".json")
        if target.exists():
            raise RuntimeError(f"Existing result {target}")
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(**meta, **row), separators=(",", ":")) + "\n")
        tmp.replace(target)
        print(f"{label}: {row['host_mean_ms']:.4f} ms, {len(trace)} physical traces", flush=True)
        model.probe_output = None
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("anchor", "control", "physical"))
    kind = parser.parse_args().kind
    dense = Path(os.environ["DENSE_REFERENCE"])
    library = {"anchor": POC / "build/attn_v6/hpoc_attn.so",
               "control": dense / "build/gate/hpoc_attn.so",
               "physical": CAMPAIGN / "build/hpoc_attn.so"}[kind]
    ext = importlib.import_module("hstu_poc.ext")
    ext._mod = importlib.import_module("hpoc_ext")
    attn = importlib.import_module("hstu_poc.attn_ext")
    torch.ops.load_library(str(library))
    attn._mod = str(library)
    grid._Tracer = PhysicalTracer if kind == "physical" else LayerTracer
    grid.run_grid = run_fixed
    sys.argv = ["p2.py", "--transport", "verbs", "--nqp", "4", "--tuned",
                "--p4", "tile", "--label", "engine", "--modes", "engine",
                "--isolated", "--clock", "host", "--budget-s", ".30",
                "--min-iters", "8", "--max-iters", "64", "--local-gb", "40",
                "--pool-gb", "40", "--out", str(RUN / "unused")]
    p2.main()
