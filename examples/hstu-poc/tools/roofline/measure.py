"""Collect one dense, isolated sweep block using the POC's normal graph and transport setup."""

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys

from dense_sweep import BATCHES, CANDIDATES, fetch_phase, test_histories, windows


def measure(model_name, phase, args, rank, world, extra, gpus=None):
    import torch
    import grid

    if rank != 0 or world != 1:
        raise ValueError("The roofline study uses one inference GPU")
    mode = args.modes
    cfg = grid.CONFIGS[model_name]
    job = os.environ["SLURM_JOB_ID"]
    device = torch.cuda.get_device_properties(0)
    fingerprint = hashlib.sha256(f"{job}/{device.uuid}".encode()).hexdigest()[:16]
    metadata = dict(
        model=model_name,
        mode=mode,
        job=job,
        phase=phase,
        device=fingerprint,
        gpu_name=device.name,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    torch.manual_seed(20261207)
    # The two large-window phases of L append to the regular fetch block.
    access = "a" if phase in ("b32", "extended") else "x"
    with torch.inference_mode(), Path(args.out).open(access, buffering=1) as stream:
        model = grid.HSTU(cfg)
        for batch in BATCHES:
            for history in test_histories(model_name):
                if mode != "recompute" and fetch_phase(model_name, batch, history) != phase:
                    continue
                torch.cuda.reset_peak_memory_stats()
                result = grid.run_cell(
                    model,
                    cfg,
                    mode,
                    [history] * batch,
                    [CANDIDATES] * batch,
                    args,
                    extra,
                    record_host_samples=True,
                )
                if mode != "recompute":
                    expected = batch * history * cfg.layers * cfg.kv_tok_bytes
                    if result["check_bad_words"] != 0 or result["bytes"] != expected:
                        raise ValueError(f"KV validation failed for {model_name} B={batch} L={history}")
                row = dict(**metadata, B=batch, L=history, C=CANDIDATES, **result)
                stream.write(json.dumps(row) + "\n")
                print(
                    f"{model_name} {mode} B={batch} L={history}: {result['host_mean_ms']:.4f} ms", flush=True
                )
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["S", "M", "L"])
    parser.add_argument("phase", choices=["regular", "b32", "extended", "reference"])
    parser.add_argument("out", type=Path, help="Existing directory for this allocation")
    opts = parser.parse_args()
    if opts.model != "L" and opts.phase in ("b32", "extended"):
        parser.error("Only model L uses additional fetch windows")
    poc = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(poc / "bench"), str(poc)]
    import grid
    import p2

    mode = "recompute" if opts.phase == "reference" else "verbs.t4s.tile"
    log = opts.out / f"{opts.model}-{mode}-{os.environ['SLURM_JOB_ID']}.jsonl"
    common = [
        "--C",
        str(CANDIDATES),
        "--modes",
        mode,
        "--isolated",
        "--clock",
        "host",
        "--min-iters",
        "8",
        "--max-iters",
        "64",
        "--budget-s",
        ".30",
        "--out",
        str(log),
    ]
    runner = partial(measure, opts.model, opts.phase)
    if mode == "recompute":
        grid.main(common, run=runner)
    else:
        pool, local = windows(opts.phase)
        p2.main(
            [
                "--transport",
                "verbs",
                "--tuned",
                "--p4",
                "tile",
                "--label",
                mode,
                "--nqp",
                "4",
                "--pool-gb",
                str(pool),
                "--local-gb",
                str(local),
                *common,
            ],
            run=runner,
        )


if __name__ == "__main__":
    main()
