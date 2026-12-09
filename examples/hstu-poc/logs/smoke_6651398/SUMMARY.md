# RDMA / GIN smoke test: job 6651398 on eos[0046,0266], 2026-11-24 PST

Allocation: `salloc -A coreai_devtech_all -p batch -N 2 --exclusive -t 01:00:00 -J coreai_devtech_all-gin.rdma-smoke --no-shell`
(started immediately; 20 batch nodes were idle). Commands as in eos-gin-runbook.md §2.2–§2.10b.

| Check | Result | Log |
|---|---|---|
| Nodes | 8× H100 80GB, driver 535.129.03, kernel 5.15.0-88, `nvidia_peermem` + `gdrdrv` loaded (both nodes) | — |
| IB compute rails | mlx5_0,3,4,5,6,9,10,11: InfiniBand, ACTIVE, 400 Gb/s, fw 28.36.2050 (both nodes); GPU k ↔ NIC PXB 1:1 as in the runbook | — |
| Container | 26.07 image: 8 GPUs, NCCL 2.30.7 per node; image sets `NCCL_NET_PLUGIN=spcx` | — |
| `ib_write_bw` GPU0↔GPU0, mlx5_0 | **396.50 Gb/s** | pt_srv.log, pt_cli.log |
| 8 rails at once (`pt8.sh`) | **3,172.1 Gb/s = 396.5 GB/s**; every pair 396.46–396.53 Gb/s | pt8/ |
| nccl-tests all_reduce 2×8, NCCL 2.32.7 | busbw **457 / 462 / 464 GB/s** at 2 / 4 / 8 GB, 0 wrong, `NET/IB/0..7/GDRDMA`, no SPCX | nt.log |
| GIN alltoall, 2 and 16 ranks, GDAKI and Proxy | all 4 **PASSED** (`GIN_IB_GDAKI` / `RMA_IB_PROXY`) | gin{2,16}_{3,2}.log |
| 16-rank alltoall NIC use | all 8 NICs, 2 ranks each (one per node), both backends | gin16_*.log |
| `ib_read_bw`: GPU0 on eos0046 reads host memory on eos0266 | **396.39 Gb/s** | rd_cli.log |
| GIN get, remote host memory, GDAKI default | line rate from 16 KB (47,254–47,267 MiB/s); 7.41 Mpps small | gin_get_host.log |

Notes
- The job name must follow `coreai_devtech_all-<subproject>.<details>` (sbatch prints a warning otherwise).
- The runbook's ❔ job-ID lookup `squeue --me -h -n <name> -o %i` works.
- perftest's server output is block-buffered when redirected, so waiting for "Waiting for client" in its log never matches. Use a fixed `sleep 20`/`25` as the runbook does.
- `pt8.sh` here is a copy that writes logs to this folder (so `$D/pt8/` from the earlier run is untouched).
