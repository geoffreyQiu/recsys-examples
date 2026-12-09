#!/usr/bin/env python3
"""HSTU KV cache: fetch vs recompute cost model (docs/hstu-kv-rdma-study.md, section 2).

Defaults: the recsys-examples HSTU inference benchmark config (8 layers, hidden 1024,
4 heads x head_dim 256, BF16, 256 candidates, 32-token pages) on an H100 SXM with
the bandwidths measured on Eos (one CX-7 NDR NIC = 396.5 Gb/s, local H2D = 55.7 GB/s).

Model, per token and layer:
  KV bytes            = 2 * heads * head_dim * kv_bytes
  recompute FLOPs     = 2*hidden*(4*heads*head_dim)   uvqk linear
                      + 2*(heads*head_dim)*hidden      output linear
                      + 2*heads*head_dim*L             causal attention over a history of L tokens
  fetch time          = bytes / bandwidth;  recompute time = FLOPs / (eff * peak)
  hybrid              = recompute some layers while the others are fetched, both in parallel
Not modelled: embedding lookups for history tokens (recompute needs them), overlap of the
fetch with embedding lookup/preprocessing, host DRAM limits when many GPUs fetch at once.

Workloads (study doc section 1b):
  read : history of L tokens fully cached remotely, C candidates (never cached), no new history.
         Compares fetching the history KV with recomputing it.
  write: prefix of P tokens whose KV is already local, S new history tokens computed now and
         written out, C candidates (C may be 0). Shows whether per-layer writes hide behind compute.

Examples:
  python3 cost_model.py                           # read workload, H100 + 1 NIC, BF16 KV
  python3 cost_model.py --kv-bytes 1              # FP8 KV
  python3 cost_model.py --peak-tflops 2250 --nic-gbs 99   # B200-class GPU + 800G NIC (assumed figures)
  python3 cost_model.py --workload write          # write workload grid
"""
import argparse
import math


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=256)
    p.add_argument("--kv-bytes", type=float, default=2.0, help="bytes per KV element: 2 = BF16, 1 = FP8 (default 2)")
    p.add_argument("--candidates", type=int, default=256)
    p.add_argument("--page-tokens", type=int, default=32)
    p.add_argument("--peak-tflops", type=float, default=989.0, help="dense BF16 peak, TFLOPS (default 989 = H100 SXM)")
    p.add_argument("--eff", type=float, nargs="+", default=[0.5, 0.3],
                   help="fractions of peak the HSTU kernels reach; the first is used for hybrid and candidates (default 0.5 0.3)")
    p.add_argument("--nic-gbs", type=float, default=49.56, help="one NIC, GB/s (default 49.56 = Eos 396.5 Gb/s)")
    p.add_argument("--h2d-gbs", type=float, default=55.7, help="local host->GPU copy, GB/s (default 55.7 = Eos GPU0)")
    p.add_argument("--nics", type=int, default=8, help="NICs for the striped-fetch column (default 8)")
    p.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192, 16384, 32768],
                   help="read workload: history lengths in tokens")
    p.add_argument("--workload", choices=["read", "write"], default="read")
    p.add_argument("--prefix", type=int, nargs="+", default=[2048, 8192, 16384], help="write workload: cached prefix P")
    p.add_argument("--suffix", type=int, nargs="+", default=[32, 256, 1024], help="write workload: new tokens S")
    p.add_argument("--write-candidates", type=int, nargs="+", default=[0, 256], help="write workload: candidates C")
    a = p.parse_args()
    if a.workload == "write":
        write_workload(a)
        return

    n, h, dh = a.layers, a.heads, a.head_dim
    peak = a.peak_tflops * 1e12
    nic, h2d, nicn = a.nic_gbs * 1e9, a.h2d_gbs * 1e9, a.nic_gbs * 1e9 * a.nics
    kv_tok = 2 * h * dh * a.kv_bytes                          # bytes per token per layer
    lin_tok = 2 * a.hidden * (4 * h * dh) + 2 * (h * dh) * a.hidden
    e0 = a.eff[0]

    def recompute_ms(L: int, eff: float) -> float:
        return n * (L * lin_tok + 2 * h * dh * L * L) / (eff * peak) * 1e3

    def fetch_ms(L: int, bw: float) -> float:
        return n * L * kv_tok / bw * 1e3

    page_kib = a.page_tokens * kv_tok / 1024
    print(f"KV per token: {kv_tok / 1024:.1f} KiB per layer, {kv_tok * n / 1024:.1f} KiB over {n} layers; "
          f"one {a.page_tokens}-token page = {page_kib:.0f} KiB per layer")
    print(f"Recompute FLOPs per token per layer: {lin_tok / 1e6:.2f} M (linears) + {2 * h * dh} x L (attention)")
    for eff in a.eff:
        bal = eff * peak / nic
        cross = (kv_tok * bal - lin_tok) / (2 * h * dh)
        where = f"fetch wins above L = {cross:,.0f} tokens" if cross > 0 else "fetch always wins"
        print(f"eff {eff:.0%}: machine balance {bal:,.0f} FLOP per NIC byte -> {where}")
    print()

    effs = " / ".join(f"{e:.0%}" for e in a.eff)
    hdr = (f"{'L':>6} {'KV/user':>9} {'1 NIC':>8} {'H2D':>8} {f'{a.nics} NICs':>8} | "
           f"{'recompute ' + effs:>22} | {'fetch/recomp':>12} | {'hybrid ideal':>12} {'hybrid layers':>18} | "
           f"{'cand.':>6} {'msgs':>6} {'FLOP/B':>7}")
    print(hdr)
    print("-" * len(hdr))
    for L in a.lengths:
        kv = n * L * kv_tok
        tf, th, tn = fetch_ms(L, nic), fetch_ms(L, h2d), fetch_ms(L, nicn)
        trs = [recompute_ms(L, e) for e in a.eff]
        tr = trs[0]
        ideal = tr * tf / (tr + tf)
        # whole-layer split: recompute k bottom layers while fetching the other n-k
        best_k, best_t = min(((k, max(k * tr / n, (n - k) * tf / n)) for k in range(n + 1)), key=lambda kt: kt[1])
        cand = n * (a.candidates * lin_tok + 4 * h * dh * a.candidates * L) / (e0 * peak) * 1e3
        msgs = n * math.ceil(L / a.page_tokens)
        flop_per_byte = (lin_tok + 2 * h * dh * L) / kv_tok
        size = f"{kv / 2**20:.0f} MiB" if kv < 2**30 else f"{kv / 2**30:.1f} GiB"
        print(f"{L:>6} {size:>9} {tf:>6.2f}ms {th:>6.2f}ms {tn:>6.2f}ms | "
              f"{' / '.join(f'{t:.2f}' for t in trs) + ' ms':>22} | "
              f"{' / '.join(f'{tf / t:.2f}' for t in trs):>12} | {ideal:>10.2f}ms "
              f"{f'{best_t:.2f}ms ({best_k} recomp.)':>18} | {cand:>4.2f}ms {msgs:>6} {flop_per_byte:>7,.0f}")
    print("\nfetch/recomp > 1: recomputing is faster. 'hybrid' and 'cand.' use the first efficiency. "
          f"'msgs' = {page_kib:.0f} KiB page messages per user.")


def write_workload(a) -> None:
    """Prefix P (KV local), suffix S computed and written out, C candidates; per user, batch 1."""
    n, h, dh = a.layers, a.heads, a.head_dim
    peak, nic, e0 = a.peak_tflops * 1e12, a.nic_gbs * 1e9, a.eff[0]
    kv_tok = 2 * h * dh * a.kv_bytes
    lin_tok = 2 * a.hidden * (4 * h * dh) + 2 * (h * dh) * a.hidden
    print(f"Write workload, eff {e0:.0%}, one NIC at {a.nic_gbs} GB/s. Per layer: compute of the S new tokens and "
          f"C candidates vs writing the S tokens' KV ({kv_tok / 1024:.0f} KiB each).")
    print("Tail = how long the last write finishes after the forward: 'per layer' issues each layer's write when "
          "that layer ends; 'bulk' writes everything after the forward.")
    hdr = (f"{'P':>6} {'S':>5} {'C':>4} | {'write':>9} {'compute':>8} | {'W/C':>5} | "
           f"{'tail per layer':>14} {'tail bulk':>9}")
    print(hdr)
    print("-" * len(hdr))
    for P in a.prefix:
        for S in a.suffix:
            for C in a.write_candidates:
                fl = (S + C) * lin_tok + 4 * h * dh * (S * P + S * (S + 1) / 2) + 4 * h * dh * C * (P + S + 1)
                c = fl / (e0 * peak) * 1e3                 # ms per layer
                w = S * kv_tok / nic * 1e3                  # ms per layer
                t = nic_free = 0.0
                for _ in range(n):                          # NIC serves writes in layer order
                    t += c
                    nic_free = max(t, nic_free) + w
                tail = max(0.0, nic_free - t)
                wbytes = n * S * kv_tok
                print(f"{P:>6} {S:>5} {C:>4} | {wbytes / 2**20:>6.1f}MiB {n * c:>6.3f}ms | {w / c:>5.2f} | "
                      f"{tail:>12.3f}ms {n * w:>7.3f}ms")
    print("\nW/C = per-layer write time / per-layer compute time. W/C < 1: per-layer writes hide behind compute "
          "(tail = one layer's write). W/C > 1: the NIC is the bottleneck; a stream of such requests saturates "
          "the NIC before the GPU.")


if __name__ == "__main__":
    main()
