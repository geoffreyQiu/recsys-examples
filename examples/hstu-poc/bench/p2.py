"""P2 driver: workload R over remote transports on 2 nodes (scripts/srun2.sh -n N -- python bench/p2.py ...).
Ranks [0, N) on node A run the grid cells (bench/grid.py) with --transport as the KV source; ranks [N, 2N) on
node B hold the store pool, filled with a seeded pattern by byte offset, so every fetch can be checked.
  gin    NCCL GIN, backend by NCCL_GIN_TYPE (3 = GDAKI, 2 = Proxy); store pool = cuMemCreate HOST_NUMA window
  verbs  CPU verbs; store pool = mmap'd host memory bound to the NIC's NUMA node, never touched by CUDA
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grid  # noqa: E402

from hstu_poc import dist as hd  # noqa: E402
from hstu_poc.ext import ext  # noqa: E402
from hstu_poc.kvsource import GinKVSource, RawGdakiSource, VerbsKVSource  # noqa: E402

NICS = ["mlx5_0", "mlx5_3", "mlx5_4", "mlx5_5", "mlx5_6", "mlx5_9", "mlx5_10", "mlx5_11"]
WORKER_CORES = [48, 50, 52, 54, 104, 106, 108, 110]   # on the socket of GPU/NIC k (DGX H100)


def fill_pool(E, buf, seed, chunk=1 << 30):
    for off in range(0, buf.numel(), chunk):
        n = min(chunk, buf.numel() - off) // 8 * 8
        E.fill_pattern_host(buf[off:off + n], 0, 0, off // 8, seed)


def main(argv=None, *, run=None):
    ap = argparse.ArgumentParser()
    grid.add_args(ap)
    ap.add_argument("--transport", required=True, choices=["gin", "verbs", "raw"])
    ap.add_argument("--pool-gb", type=float, default=48)
    ap.add_argument("--local-gb", type=float, default=36)
    ap.add_argument("--nctx", type=int, default=4, help="GIN contexts for reads (P2: 4 needed for line rate with queued reads)")
    ap.add_argument("--nqp", type=int, default=2, help="verbs QPs")
    ap.add_argument("--flush", type=int, default=0, help="verbs: 1 = cuFlushGPUDirectRDMAWrites per layer")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--variants", type=int, default=8, help="user sets rotated over requests (distinct users)")
    ap.add_argument("--p4", default="5a", choices=["5a", "copy", "pdl", "fused", "pdl_early", "tile"],
                    help="P4 wait variant (tile: per-tile waits)")
    ap.add_argument("--store-gpu", action="store_true", help="GIN diagnostic: store window in the store node's GPU "
                    "memory instead of host memory (no data fill, so no data check)")
    ap.add_argument("--label", default=None, help="mode name of the transport in --modes and the results (default: --transport)")
    ap.add_argument("--zc", action="store_true", help="GDAKI: zero-copy request descriptor (no per-request table copy)")
    ap.add_argument("--side-post", action="store_true", help="GDAKI: post kernel on a side branch of the graph")
    ap.add_argument("--adapt-ctx", action="store_true", help="GIN: only as many contexts as a layer has segments")
    ap.add_argument("--spin", action="store_true", help="CPU verbs: the worker busy-polls for requests")
    ap.add_argument("--inline-post", action="store_true", help="CPU verbs: post from the request thread when idle")
    ap.add_argument("--tuned", action="store_true", help="every latency option above that applies to the transport")
    a = ap.parse_args(argv)
    if a.tuned:
        a.zc = a.side_post = a.adapt_ctx = a.spin = a.inline_post = True
    rank, world, local = hd.init()

    def tune(src):
        src.zc, src.side_post = a.zc, a.side_post
        src.adapt_ctx = a.adapt_ctx
        return src
    from hstu_poc.kvsource import RemoteKV
    RemoteKV.variants = a.variants
    n = world // 2
    infer = rank < n
    peer = rank + n if infer else rank - n
    infer_group = hd.subgroup(range(n))
    E = ext()
    a.ext = E
    pool = int(a.pool_gb * 2**30)
    t0 = time.time()
    if a.transport == "gin":
        uid = hd.bcast(E.gin_unique_id() if rank == 0 else None)
        # NCCL 2.32.7 ("elastic GIN") needs identical window sizes on all ranks: local window = store pool size
        nbytes = int(max(a.local_gb, a.pool_gb)) * 2**30
        pool = nbytes
        tr = E.GinKV(uid, rank, world, nbytes, (not infer) and not a.store_gpu, n_ctx=a.nctx + 2, queue_depth=2048, strong_signals=True,
                     n_signals=4)
        make = lambda cfg: tune(GinKVSource(cfg, tr, E, peer, pool, n_ctx=a.nctx)).p4_init(a.p4)  # noqa: E731
    elif a.transport == "raw":
        # raw GDAKI on the inference side; the store is the same GPU-less verbs pool as for CPU verbs
        if infer:
            tr = E.RawGdaki(NICS[local], int(a.local_gb * 2**30), a.nqp, 4096)
        else:
            tr = E.VerbsKV(NICS[local], pool, False, a.nqp, 64, 0, -1)
        infos = hd.gather(tr.local_info())
        tr.connect(infos[peer])
        make = lambda cfg: tune(RawGdakiSource(cfg, tr, E, pool)).p4_init(a.p4)  # noqa: E731
    else:
        nbytes = int(a.local_gb * 2**30) if infer else pool
        tr = E.VerbsKV(NICS[local], nbytes, infer, a.nqp, 64, a.flush, WORKER_CORES[local])
        infos = hd.gather(tr.local_info())
        tr.connect(infos[peer])
        if infer:
            tr.set_spin(a.spin)
            tr.set_inline_post(a.inline_post)
        make = lambda cfg: VerbsKVSource(cfg, tr, E, pool).p4_init(a.p4)  # noqa: E731
    if not infer and not (a.transport == "gin" and a.store_gpu):
        fill_pool(E, tr.local(), a.seed)
    if a.transport == "gin" and a.store_gpu:
        a.ext = None          # no store pattern -> skip the data check
    hd.barrier()
    if rank == 0:
        extra = f" GDR writes ordering attr {tr.gdr_writes_ordering()}" if a.transport == "verbs" else ""
        print(f"P2 {a.transport} (NCCL_GIN_TYPE={os.environ.get('NCCL_GIN_TYPE', '-')}) ready in "
              f"{time.time() - t0:.0f} s: {n} inference + {n} store ranks, pool {a.pool_gb} GB/rank{extra}", flush=True)
    if infer:
        hd.GROUP = infer_group
        runner = run or grid.run_grid
        runner(a, rank, n, {a.label or a.transport: make, "local_buf": tr.local()}, gpus=n)
        hd.GROUP = None
    hd.barrier()
    tr.destroy()


if __name__ == "__main__":
    main()
