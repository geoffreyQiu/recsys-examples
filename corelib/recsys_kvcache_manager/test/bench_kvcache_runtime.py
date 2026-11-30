# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Op-level latency benchmark for the native KV-cache runtime.

Replays the operator sequence of ExportKVCachedInferenceRankingGR.forward
(lookup, allocate, onboard_launch, onboard_wait, KV append, offload_launch,
request_finish, host copy of the output) against a real FlexKV server, with
synthetic GPU work in place of embedding and attention. No checkpoint, dataset
or model export is needed.

Cases (--case all runs recompute, gpu_hit and cpu_hit):
  recompute    new users in every request: GPU and CPU miss, full append and
               publication.
  gpu_hit      the same users, fully resident; --append N adds N tokens per
               request.
  cpu_hit      published users whose GPU copy is evicted before each request.
  cpu_hit_lru  round-robin over --cpu-groups user groups; size --pages so that
               LRU eviction in allocate makes every request a CPU hit.

--threads N runs N request streams at once, each with its own thread, CUDA
stream and users.

Needs CUDA, FlexKV and a built kvcache_manager_ops.so. Example, from the
repository root:
  python corelib/recsys_kvcache_manager/test/bench_kvcache_runtime.py \
      --library corelib/recsys_kvcache_manager/build/kvcache_manager_ops.so \
      --case all --threads 2 --output /tmp/kv-bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import threading
import time
from pathlib import Path

import torch


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    index = min(len(ordered) - 1, max(0, int(round(q / 100.0 * (len(ordered) - 1)))))
    return ordered[index]


def summarize(values):
    return {
        "mean_us": statistics.fmean(values) * 1e6,
        "p50_us": percentile(values, 50) * 1e6,
        "p90_us": percentile(values, 90) * 1e6,
        "p99_us": percentile(values, 99) * 1e6,
        "n": len(values),
    }


def start_server(directory: Path, args):
    os.environ["FLEXKV_ENABLE_MPS"] = "0"
    os.environ["FLEXKV_SERVER_CLIENT_MODE"] = "1"
    # INFO logging costs the single-threaded server several lines per request.
    os.environ.setdefault("FLEXKV_LOG_LEVEL", "WARNING")
    from flexkv.common.config import CacheConfig, ModelConfig
    from flexkv.server.server import KVServer

    model = ModelConfig(
        num_layers=args.layers,
        num_kv_heads=args.heads,
        head_size=args.dim,
        dtype=torch.bfloat16,
        tp_size=1,
        dp_size=1,
    )
    block_bytes = args.layers * 2 * args.page * args.heads * args.dim * 2
    blocks = max(1024, int(args.cpu_cache_gb * 1024**3 // block_bytes))
    cache = CacheConfig(
        tokens_per_block=args.page,
        num_cpu_blocks=blocks,
        num_tmp_cpu_blocks=max(16, args.batch),
        num_local_blocks=blocks,
        enable_ssd=False,
        enable_p2p_cpu=False,
        enable_p2p_ssd=False,
    )
    receive = f"ipc://{directory}/server.sock"
    register = f"ipc://{directory}/register.sock"
    settings = {
        "server_recv_port": receive,
        "gpu_register_port": register,
        "num_layers": args.layers,
        "num_kv_heads": args.heads,
        "head_size": args.dim,
        "tokens_per_page": args.page,
        "tokens_per_chunk": args.page,
        "num_primary_cache_pages": args.pages,
        "num_buffer_pages": 0,
        "max_batch_size": args.batch,
        "max_sequence_length": args.max_seq,
        "device_idx": 0,
        "dtype": "bfloat16",
        "host_kvstorage_backend": "flexkv",
    }
    for item in args.config:
        key, _, value = item.partition("=")
        settings[key] = value
    path = directory / "runtime.yaml"
    path.write_text("".join(f"{key}: {value}\n" for key, value in settings.items()))
    os.environ["KVCACHE_MANAGER_CONFIG_FILE"] = str(path)
    server = KVServer.create_server(
        model_config=model,
        cache_config=cache,
        server_recv_port=receive,
        gpu_register_port=register,
        inherit_env=True,
    )
    time.sleep(3)
    return server


class Replay:
    def __init__(self, args, cycles_per_us=None):
        self.args = args
        self.ops = torch.ops.kvcache_manager_ops
        self.anchor = torch.empty(0, dtype=torch.int64)
        self.sentinel = torch.full((1,), -1, dtype=torch.int64)
        self.ops.init_kvcache(self.anchor)
        self.cycles_per_us = cycles_per_us or self.calibrate()
        self.window = (0.0, 0.0)  # wall-clock span of the measured steps
        self.has_finish = hasattr(self.ops, "request_finish")
        self.has_stats = hasattr(self.ops, "runtime_stats")
        self.stats_before = None
        self.timings = {}

    @staticmethod
    def calibrate():
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        cycles = 10_000_000
        torch.cuda._sleep(50_000_000)  # raise clocks before measuring
        torch.cuda.synchronize()
        start.record()
        torch.cuda._sleep(cycles)
        end.record()
        end.synchronize()
        return cycles / (start.elapsed_time(end) * 1000.0)

    def gpu_work(self, microseconds):
        if microseconds > 0:
            torch.cuda._sleep(int(microseconds * self.cycles_per_us))

    def timed(self, name, fn, *args):
        begin = time.perf_counter()
        result = fn(*args)
        self.timings.setdefault(name, []).append(time.perf_counter() - begin)
        return result

    def append_kv(self, tables, alloc):
        """Write every new history token with an index_put, like the HSTU append."""
        nnz = int(alloc[9].item())  # CPU scalar, no device sync
        if nnz == 0:
            return
        pages, indptr = alloc[0].long(), alloc[2].long()
        batch_index, position = alloc[7].long(), alloc[8].long()
        page = pages[indptr[batch_index] + position // self.args.page]
        offset = position % self.args.page
        value = (batch_index.view(-1, 1, 1, 1) + position.view(-1, 1, 1, 1) % 7).to(
            torch.bfloat16
        )
        value = value.expand(nnz, 2, self.args.heads, self.args.dim)
        for table in tables:
            table[page, :, offset, :, :] = value

    @torch.inference_mode()
    def request(self, ids, lengths, *, publish=True):
        ops, args = self.ops, self.args
        begin = time.perf_counter()
        lookup = self.timed("lookup", ops.lookup, ids, lengths, ids)
        alloc = self.timed("allocate", ops.allocate, ids, lengths, lookup[1], lookup[5])
        launched = self.timed(
            "onboard_launch",
            ops.onboard_launch,
            ids,
            lengths,
            lookup,
            alloc[0],
            alloc[2],
        )
        self.gpu_work(args.embed_us)
        independent = torch.ones(1, device="cuda")
        tables = self.timed("onboard_wait", ops.onboard_wait, launched[2], independent)
        self.append_kv(tables, alloc)
        self.gpu_work(args.predict_us)
        logits = independent * 2
        ticket = None
        if publish:
            ticket = self.timed(
                "offload_launch",
                ops.offload_launch,
                ids,
                lengths,
                lookup[1],
                lookup[5],
                lookup[2],
                lookup[3],
                alloc[0],
                alloc[2],
                [self.sentinel],
                logits,
            )
        if self.has_finish:
            logits = self.timed("request_finish", ops.request_finish, logits, ticket)
        out = logits.cpu()
        if args.reap_each_request:
            # Included in the request's latency.
            self.timed(
                "offload_reap_completed", ops.offload_reap_completed, self.anchor
            )
        elapsed = time.perf_counter() - begin
        return elapsed, lookup, out

    def flush(self):
        self.ops.offload_flush(self.anchor)

    def stats(self):
        return self.ops.runtime_stats(self.anchor).tolist() if self.has_stats else None

    def evict(self, ids):
        self.ops.evict_kvcache(ids, True, self.anchor)


def run_case(replay, case, args, next_uid):
    batch, history = args.batch, args.history
    lengths = torch.full((batch,), history, dtype=torch.int64)
    latencies, hits = [], []
    replay.timings = {}

    def measuring(step):
        if step == args.warmup:
            replay.timings = {}  # per-op numbers cover measured steps only
            replay.stats_before = replay.stats()
            replay.window = (time.perf_counter(), 0.0)
        return step >= args.warmup

    def ids_from(start):
        return torch.arange(start, start + batch, dtype=torch.int64)

    if case == "recompute":
        for step in range(args.warmup + args.iters):
            ids = ids_from(next_uid)
            next_uid += batch
            measured = measuring(step)
            elapsed, lookup, _ = replay.request(
                ids, lengths, publish=not args.no_publish
            )
            if measured:
                latencies.append(elapsed)
                hits.append(int(lookup[1].sum()))
    elif case == "gpu_hit":
        ids = ids_from(next_uid)
        next_uid += batch
        replay.request(ids, lengths, publish=not args.no_publish)
        replay.flush()  # time the steady state, not the first publication
        current = lengths.clone()
        if (
            args.append
            and history + args.append * (args.warmup + args.iters) > args.max_seq
        ):
            raise SystemExit(
                "--append would exceed --max-seq: reduce --iters or --history"
            )
        for step in range(args.warmup + args.iters):
            if args.append:
                current = current + args.append
            measured = measuring(step)
            elapsed, lookup, _ = replay.request(
                ids, current, publish=not args.no_publish
            )
            if measured:
                latencies.append(elapsed)
                hits.append(int(lookup[3].sum()))
    elif case == "cpu_hit_lru":
        groups = max(2, args.cpu_groups)
        pool = [ids_from(next_uid + g * batch) for g in range(groups)]
        next_uid += groups * batch
        for ids in pool:
            replay.request(ids, lengths, publish=True)
        replay.flush()
        for step in range(args.warmup + args.iters):
            ids = pool[step % groups]
            measured = measuring(step)
            elapsed, lookup, _ = replay.request(
                ids, lengths, publish=not args.no_publish
            )
            if measured:
                latencies.append(elapsed)
                hits.append(int(lookup[5].sum()))
    elif case == "cpu_hit":
        groups = max(2, args.cpu_groups)
        pool = [ids_from(next_uid + g * batch) for g in range(groups)]
        next_uid += groups * batch
        for ids in pool:
            replay.request(ids, lengths, publish=True)
        replay.flush()
        for step in range(args.warmup + args.iters):
            ids = pool[step % groups]
            replay.flush()
            replay.evict(ids)
            measured = measuring(step)
            elapsed, lookup, _ = replay.request(
                ids, lengths, publish=not args.no_publish
            )
            if measured:
                latencies.append(elapsed)
                hits.append(int(lookup[5].sum()))
    else:
        raise ValueError(case)
    replay.window = (replay.window[0], time.perf_counter())
    stats_after = replay.stats()
    replay.flush()
    ops_summary = {name: summarize(values) for name, values in replay.timings.items()}
    result = {
        "latency": summarize(latencies),
        "mean_hit_tokens_per_request": statistics.fmean(hits) if hits else 0,
        "ops": ops_summary,
    }
    if stats_after is not None and replay.stats_before is not None:
        names = ["sent", "completed", "failed", "dropped"]
        result["publications_during_measurement"] = {
            name: stats_after[i] - replay.stats_before[i]
            for i, name in enumerate(names)
        }
    return next_uid, result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="concurrent request streams (model instances)",
    )
    parser.add_argument(
        "--case",
        default="all",
        choices=["all", "recompute", "gpu_hit", "cpu_hit", "cpu_hit_lru"],
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--history", type=int, default=2048)
    parser.add_argument(
        "--append", type=int, default=0, help="new tokens per gpu_hit request"
    )
    parser.add_argument("--max-seq", type=int, default=8320)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--page", type=int, default=32)
    parser.add_argument("--pages", type=int, default=32768)
    parser.add_argument("--cpu-cache-gb", type=float, default=8.0)
    parser.add_argument("--cpu-groups", type=int, default=4)
    parser.add_argument("--embed-us", type=float, default=300.0)
    parser.add_argument("--predict-us", type=float, default=700.0)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--no-publish", action="store_true", help="skip offload_launch")
    parser.add_argument(
        "--reap-each-request",
        action="store_true",
        help="also call offload_reap_completed after each request",
    )
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="extra runtime YAML entries, key=value",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    os.environ.pop("KVCACHE_MANAGER_OPS_LIB_DIR", None)
    os.environ["KVCACHE_MANAGER_OPS_LIB"] = str(args.library.resolve())
    torch.ops.load_library(str(args.library.resolve()))
    if (
        args.append
        and args.history + args.append * (args.warmup + args.iters) > args.max_seq
    ):
        raise SystemExit("--append would exceed --max-seq: reduce --iters or --history")
    cases = ["recompute", "gpu_hit", "cpu_hit"] if args.case == "all" else [args.case]
    result = {
        "library": str(args.library),
        "gpu": torch.cuda.get_device_name(),
        "args": vars(args) | {"library": str(args.library), "output": str(args.output)},
        "cases": {},
    }
    server = replay = None
    with tempfile.TemporaryDirectory(prefix="kv-bench-") as directory:
        try:
            server = start_server(Path(directory), args)
            replay = Replay(args)
            replays = [replay] + [
                Replay(args, replay.cycles_per_us) for _ in range(args.threads - 1)
            ]
            next_uids = [1 + t * 100_000_000 for t in range(args.threads)]
            for case in cases:
                outcomes = [None] * args.threads
                stats_before = replay.stats()

                def run(t):
                    with torch.cuda.stream(torch.cuda.Stream()):
                        outcomes[t] = run_case(replays[t], case, args, next_uids[t])

                if args.threads == 1:
                    run(0)  # the calling thread, as with single-instance callers
                else:
                    threads = [
                        threading.Thread(target=run, args=(t,))
                        for t in range(args.threads)
                    ]
                    for thread in threads:
                        thread.start()
                    for thread in threads:
                        thread.join()
                if any(outcome is None for outcome in outcomes):
                    raise RuntimeError(f"a replay thread of case {case} failed")
                next_uids = [outcome[0] for outcome in outcomes]
                case_result = outcomes[0][1]
                if args.threads > 1:
                    # runtime_stats is process-wide: report it once per case.
                    for outcome in outcomes:
                        outcome[1].pop("publications_during_measurement", None)
                    case_result = {"threads": [outcome[1] for outcome in outcomes]}
                    stats_after = replay.stats()
                    if stats_before is not None and stats_after is not None:
                        names = ["sent", "completed", "failed", "dropped"]
                        case_result["publications_during_case"] = {
                            name: stats_after[i] - stats_before[i]
                            for i, name in enumerate(names)
                        }
                begin = min(r.window[0] for r in replays)
                end = max(r.window[1] for r in replays)
                case_result["requests_per_second"] = (
                    args.threads * args.iters / (end - begin)
                )
                result["cases"][case] = case_result
                latency = [outcome[1]["latency"]["p50_us"] for outcome in outcomes]
                print(
                    case,
                    "p50_us",
                    [round(value) for value in latency],
                    "requests/s",
                    round(case_result["requests_per_second"]),
                    flush=True,
                )
        finally:
            if replay is not None:
                replay.ops.shutdown_runtime(replay.anchor)
            if server is not None:
                server.shutdown()
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
