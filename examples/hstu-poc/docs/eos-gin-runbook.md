# GPUDirect RDMA and NCCL GIN on Eos

Measured platform and transport calibration for the HSTU study. The [microbenchmark driver](../tools/p0.sh), [measured rates](../logs/p0/RESULTS.txt) and [latency calibration](../results/sol_lat/) accompany the inference results.

## 3. Results (by NCCL version)

**NCCL 2.30.7, from the NGC 26.07 image, network through the image's SPCX plugin**

| Test | Result |
|---|---|
| PyTorch all-reduce, 2 nodes × 8 GPUs | `ok 16.0` (correct). `via NET/SPCX/0..7/GDRDMA`: GPUDirect RDMA on all 8 rails |
| Setting `NCCL_NET_PLUGIN=none` on the host | No effect: the image's `NCCL_NET_PLUGIN=spcx` wins |

**NCCL 2.32.7, your build from source, through `run.sh` (built-in IB transport)**

| Test | Result |
|---|---|
| nccl-tests all_reduce, 2 × 8 GPUs | busbw **458 / 463 / 465 GB/s** at 2 / 4 / 8 GB (algbw 244–248 GB/s), 0 wrong. `NET/IB/0..7/GDRDMA` |
| GIN alltoall, 2 ranks (1 per node), GDAKI | PASSED. Backend `GIN_IB_GDAKI` on `mlx5_0`, `NCCL_GIN_TYPE=3` honored |
| GIN alltoall, 2 ranks, Proxy | PASSED. Backend `RMA_IB_PROXY` on `mlx5_0` |
| GIN alltoall, 16 ranks (8 per node), GDAKI and Proxy | Both PASSED. Backend and NIC lines not inspected |

**GIN performance, NCCL 2.32.7** (2 ranks, GPU0↔mlx5_0 on both nodes; default options: `rsm=gpu`, no aggregation, credit checks on)

| Metric | GDAKI (`NCCL_GIN_TYPE=3`) | Proxy (`NCCL_GIN_TYPE=2`) |
|---|---|---|
| Put ping-pong latency (one-way), 4 B | 7.73 µs | 7.25 µs |
| … at 64 KB / 1 MB | 9.98 / 31.6 µs | 8.97 / 30.2 µs |
| Put message rate, 4 B – 1 KB (16 CTAs × 32 threads) | **8.25 Mpps** | **13.3–13.9 Mpps** |
| Put bandwidth at 64 KB and above | 47,250–47,265 MiB/s (= 396.5 Gb/s, line rate) | same |
| Smallest size at ~line rate | 16 KB | 4 KB |

**GDAKI tuned** (same setup; throughput run with `--gin_rsm cta --gin_ag --gin_skip_credit_check`, latency run with `--gin_rsm thread`)

| Metric | GDAKI tuned | GDAKI default / Proxy default |
|---|---|---|
| Put ping-pong latency, 4 B | **6.05 µs** | 7.73 / 7.25 µs |
| … at 1 MB | 29.7 µs | 31.6 / 30.2 µs |
| Put message rate, 4–256 B | **~110 Mpps** | 8.25 / ~13.6 Mpps |
| Put bandwidth at 1 KB | 45,194 MiB/s (~96% of line rate) | 8,056 / 13,259 MiB/s |
| Put bandwidth, 4 KB – 4 MB | 47,038–47,264 MiB/s (line rate) | same |

- `--gin_skip_credit_check` is only safe when outstanding requests can never exceed the queue depth [GINOPT].
- Proxy was not re-run with the same flags, and which flag gives the gain has not been isolated.

**Remote host memory → local GPU** (✅)

| Test | Result |
|---|---|
| `ib_read_bw`: A's GPU0 RDMA-reads B's host memory (NUMA 0) over mlx5_0 | **396.53 Gb/s** (line rate) |
| GIN `ginGetBW_perf --remote_mem_type host`, GDAKI, default options | Line rate from 16 KB (47,267 MiB/s); 7.44 Mpps for small messages |

**Without NCCL (perftest)**

| Test | Result |
|---|---|
| `ib_write_bw`, GPU0↔GPU0 over mlx5_0, 8 MB, 2 QPs | **396.49 Gb/s** (≈ 49.6 GB/s). Same as the UCX team's host-memory number on Eos (396.48 Gb/s) 📄 |
| All 8 GPU↔NIC pairs at once (`pt8.sh`) | **3,172 Gb/s = 396.5 GB/s** total, 396.5 Gb/s per pair |

**Informational GIN log lines (not errors):**
- `GIN GDAKI Q counter not available … default counter set`
- `dataDirectNic=0`
- `preHopper=0`

---

