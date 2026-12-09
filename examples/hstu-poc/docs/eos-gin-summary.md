# Eos RDMA / NCCL GIN study: summary

**Date:** 2026-11-23/24 (PST)
**Where:** Eos, 2 × DGX H100 nodes, account `coreai_devtech_all`, jobs 6640714 and 6641425
**Commands and details:** [eos-gin-runbook.md](eos-gin-runbook.md)

**Goal:** a multi-node platform for GPUDirect RDMA and NCCL GIN work (GDAKI and Proxy backends). The current focus is **remote host memory → local GPU**.

## Platform (verified on the nodes)
- **Per node:** 8 × H100 80GB, and 8 × ConnectX-7 400 Gb/s InfiniBand NDR compute NICs paired 1:1 with the GPUs (PXB). Also 2 IB storage NICs and one 100 GbE Ethernet port. RoCE ports are down.
- **Software:** driver 535.129.03, kernel 5.15, `nvidia_peermem` and `gdrdrv` loaded. GPUDirect RDMA works through peermem only (no dma-buf).
- **Container:** NGC PyTorch 26.07 (CUDA 13.3.1, NCCL 2.30.7). It runs on driver 535 through CUDA forward compatibility.

## Results
**NCCL 2.30.7** (from the NGC image; networking through the image's SPCX plugin)
- PyTorch all-reduce over 2 × 8 GPUs: correct, with GPUDirect RDMA on all 8 rails.

**NCCL 2.32.7** (your build; NCCL's built-in IB transport)
- nccl-tests all-reduce over 2 × 8 GPUs: **busbw ~465 GB/s** at 8 GB, GPUDirect RDMA on all 8 rails.
- GIN alltoall example: **PASSED** with both GDAKI and Proxy, at 2 and 16 ranks.
- GIN performance (1 rank per node, GPU0 ↔ mlx5_0):

  | | GDAKI default | Proxy default | GDAKI tuned* |
  |---|---|---|---|
  | Put latency, 4 B | 7.73 µs | 7.25 µs | **6.05 µs** |
  | Put message rate, small messages | 8.25 Mpps | ~13.6 Mpps | **~110 Mpps** |
  | Near line rate from | 16 KB | 4 KB | **1 KB** |
  | Large messages | line rate | line rate | line rate |

  \* `--gin_rsm cta --gin_ag --gin_skip_credit_check` for throughput, `--gin_rsm thread` for latency. Proxy wasn't re-run with these flags.

- GIN get from **remote host memory** (GDAKI, default options): **line rate** from 16 KB.

**Without NCCL** (perftest, and a local PyTorch copy test)

| Measurement | Result |
|---|---|
| GPU → GPU RDMA write, one NIC | **396.5 Gb/s ≈ 49.6 GB/s** (line rate) |
| All 8 GPU↔NIC pairs at once | **396.5 GB/s** total |
| Remote host memory → local GPU, RDMA read | **396.5 Gb/s** (line rate) |
| Local GPU0: H2D / D2H | **55.7 / 55.3 GB/s** |
| Local GPU0: HBM (read + write) | **~3.03 TB/s** |

## Conclusions
- **RDMA per NIC is about the same as H2D** (~50 vs ~56 GB/s; both are PCIe-sized) and **~61× below HBM**. The network is the bottleneck, so optimizing for it is worthwhile.
- **All RDMA figures are one direction.** NDR is full duplex, so both directions at once could reach up to ~2×; not measured.
- **Bandwidth scales per GPU↔NIC pair** (~50 GB/s each). A node reaches 396.5 GB/s only when all 8 GPUs use their own rails. One GPU alone gets ~50 GB/s.
- **GIN defaults favored Proxy; with the tuning flags GDAKI is far ahead.** The defaults were the bottleneck, not GDAKI.
- **Remote host memory → local GPU works at line rate** on Eos, with both verbs and GIN.
- **Eos is a good platform for Hopper/CX-7/NDR development and baselines.** Its limits:
  - old driver and kernel (no dma-buf, so no VMM/multi-segment GIN buffers)
  - CX-7 (no hardware reliable doorbell, no Data Direct)
  - NDR rather than XDR, and no multi-node NVLink
  - a shared fabric

  Check newer-generation behavior (Blackwell, CX-8, XDR) on the ASE pre-clusters.
- **NIXL** (from its docs; not run): it uses RDMA (UCX, libfabric, GPUNetIO/GDAKI), does **not** use NCCL GIN, and supports DRAM/VRAM read and write, including remote host → local GPU.
- **GIN vs NIXL:**
  - **Same level:** GIN and the **NIXL Device API**. Both are APIs your own GPU kernels call; they sit on different lower layers (DOCA GPUNetIO vs UCX).
  - **Not the same level:** the **NIXL GPUNetIO plugin** is a host-driven backend. Its counterpart is GIN's GDAKI backend, not GIN itself.
  - **The real difference is scope:** GIN is NCCL-communicator-based and combines with NVLink (LSA) for collective and expert-parallel kernels. NIXL is agent-based, with dynamic peers and DRAM/VRAM/storage memory, for inference data movement.
  - **Performance:** at the NIC level it should be similar (not compared).
  - **CPU use:**
    - **No CPU in the hot path:** GIN GDAKI (in its basic mode) and the NIXL Device API. Your kernel posts the work itself.
    - **A busy-polling CPU thread posts the work:** GIN Proxy and NIXL's UCX host API.
    - **NIXL GPUNetIO plugin:** the CPU *starts* each transfer (API call + kernel launch), then GPU threads post the individual RDMA operations. So it can't be mixed into your own kernel.
    - **Not measured:** the CPU cost itself (runbook §5b).

## Eos gotchas that mattered
- **MPI programs in the 26.07 image** need `OMPI_MCA_coll=^ucc` (driver 535's NVML lacks a symbol UCC needs).
- **Set NCCL variables inside the container**, via the `run.sh` wrapper: the image sets `NCCL_NET_PLUGIN=spcx`.
- **Launch `srun` from the login node** with `--jobid=$J --overlap` and explicit `-N`/`-n`. Export your variables, and don't reuse `A`/`B` as loop variables.
- **perftest** needs `libpci-dev` to build. Run it with `--cuda_mem_type=0` on Eos.

