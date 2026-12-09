# HSTU remote KV cache over RDMA and GIN: cases, predictions, POC plan

**Date:** 2026-11-24 PST.
- **Round 2** added the agreed names, the workloads, the layers under GIN, the GIN completion model and local GPU KV modes.
- **Round 3** adds:
  - the layer map of RDMA approaches and the shared PCIe link
  - raw GDAKI vs GIN-GDAKI
  - writes of fresh sequences
  - fusing the wait into attention
  - non-paged KV first

- **Round 4 adds:** the baseline grid (§3.1), the serving and GPU/CPU balance phases with throughput ceilings (§10), peripheral items such as green contexts (§12), and decisions for you (§13).
- **Round 5 adds:** DMA-BUF vs nvidia_peermem (§1.3), your decisions (§13), and the agreed POC design details: model configs, embedding, pre/postprocessing, inputs, cache bookkeeping, environment (§14).

**Status:** this is the pre-study analysis. P0–P6 have since been run; the measured answers are in [results.md](results.md) (final report, 2026-11-25).

**Names used throughout (agreed)**
- **CPU verbs:** a CPU thread posts RDMA work requests (libibverbs).
- **GIN-Proxy:** a GPU kernel queues NCCL GIN operations; a CPU proxy thread posts them.
- **GIN-GDAKI:** GPU threads post RDMA work requests through NCCL GIN.
- **Raw GDAKI:** GPU threads post RDMA work requests through DOCA GPUNetIO directly, without NCCL. This is a candidate fourth transport.

All four move data over the same GPUDirect RDMA path (§1).

**Inputs read**
- recsys-examples `main` at `ec1b77e` (2026-11-23), cloned in [../repos/recsys-examples](../../..): `examples/hstu/{inference,modules,model,configs,ops/pt_ops}`, `examples/commons/ops/cuda_ops`, `corelib/recsys_kvcache_manager`, `docker/Dockerfile`
- FBGEMM HSTU kernels at the pinned `d6249db` ([../repos/FBGEMM](https://github.com/pytorch/FBGEMM/tree/d6249db), `fbgemm_gpu/experimental/hstu`: Python wrapper, `src/hstu_hopper/` C++ kernel, README); FlexKV README (pin `e25e05a`)
- NCCL 2.32.7, under `$D=/lustre/fsw/coreai_devtech_all/junyiq`:
  - public headers: `$D/src/nccl/build/include/nccl_device/{gin.h, core.h, impl/gin__funcs.h, gin/gdaki/gin_gdaki.h, gin/proxy/gin_proxy.h}`
  - GDAKI host code and the bundled DOCA GPUNetIO: `$D/src/nccl/src/transport/net_ib/gdaki/` (`gin_host_gdaki.cc`, `doca-gpunetio/`)
  - docs and examples: `$D/src/nccl/docs/userguide/source/{usage/deviceapi.rst, api/comms.rst, api/flags.rst}`, `$D/src/nccl/docs/examples/06_device_api/`
- Eos measurements: [eos-gin-runbook.md](eos-gin-runbook.md) §3; smoke runs in [../logs/smoke_6651398/](../logs/smoke_6651398/SUMMARY.md) and [../logs/smoke_6651801/](../logs/smoke_6651801/summary.txt), whose GIN logs also show how GDAKI was configured on Eos

**Markers:** ✅ read in source or measured on Eos · 🧮 computed with [../tools/cost_model.py](../tools/cost_model.py) · ❔ prediction or unverified

---

## 0. Short answers

1. **Cases 1–6:**
   - Cases 1–4 are the four data paths of a remote KV tier and make sense, with corrections (§5).
   - **Case 5:** the approved 5′ (a post kernel, then a wait kernel before each attention) comes first. Fusing the wait into a C++ attention kernel, at its start (i) or right before each KV tile load (ii), follows as experiments (§5.4).
   - **Case 6** becomes 6′: a pack (non-paged) or append (paged) kernel that also issues the put.
2. **Start in one kernel, finish in a later one:** yes, for reads and writes, in GIN-GDAKI and GIN-Proxy, and natively in raw GDAKI (§5.1). It follows from the implementation, so P0 must confirm it with a micro-test.
3. **Raw GDAKI vs GIN-GDAKI** (§1.2):
   - **CPU:** neither uses the CPU per operation when the GPU rings the NIC's doorbell itself. They share the same DOCA GPUNetIO code, so they fall back to a CPU doorbell thread under the same conditions.
   - **Speed:** for our large messages they are identical. GIN's `get` is a few loads plus the same `doca_gpu_dev_verbs_get` call.
   - **Code:** raw GDAKI means more host setup code but a simpler model with fewer constraints.
4. **Layer map of the RDMA approaches:** see §1.1. Only remote → local mechanisms suitable for KV are covered; FP8 KV is deferred as orthogonal.
5. **The shared PCIe link:** host→GPU copies and NIC→GPU RDMA share the GPU's one PCIe x16 link *in the same direction*. Together they top out at about 55 GB/s and split it. Reads (into the GPU) and writes (out of it) don't compete (§7.1).
6. **Recompute is the bar to beat.** On H100 with one 400G NIC, fetching HSTU KV only beats recomputing it above about **7k–15k history tokens** (§4). Recompute and a hybrid (recompute some layers while fetching the rest) are in the plan.
7. **Local GPU KV:** start with **non-paged** KV (your choice). It adds little work and uses the C++ Hopper kernel, which the fusion experiments need anyway (§5.3).
8. **What the comparison optimizes:** the highest throughput at a fixed p99 end-to-end latency, measured with a thin serving layer (no Triton) and dynamic batching (P5). Per-request latency comes along with it. The baselines first cover a grid of lengths, candidates and batch sizes (§3.1). Where transfer work should run, GPU SMs or CPU cores, is a later, separate phase (P6).

---

## 1. The implementations and the layers under them

| Name | Who posts the RDMA work | How completion reaches the GPU | Library | Needs NCCL? |
|---|---|---|---|---|
| **CPU verbs** | A CPU thread (`ibv_post_send`) | The CPU polls the completion queue, then sets a flag the GPU waits on | libibverbs + mlx5 | No |
| **GIN-Proxy** | A GPU kernel queues a descriptor; a CPU proxy thread posts it | The GPU polls a ticket that the proxy advances | NCCL | Yes |
| **GIN-GDAKI** | GPU threads write the work request and ring the NIC's doorbell | The GPU polls the completion queue, which lives in GPU memory | NCCL, with its bundled DOCA GPUNetIO | Yes |
| **Raw GDAKI** | Same as GIN-GDAKI | Same (DOCA tickets, CQ polling) | DOCA GPUNetIO (NCCL's bundled copy, or the DOCA SDK) | No |

**GPUDirect RDMA** is the data path: the NIC reads and writes GPU memory directly over PCIe. It is a driver capability (GPU driver + `nvidia_peermem` or dma-buf + NIC driver). It needs no NCCL, and every option here uses it.

**GDAKI** (GPUDirect Async, Kernel-Initiated; NVSHMEM's version is called IBGDA) is what lets a GPU thread start an RDMA operation:
- **Setup, on the CPU, once:**
  - create the RC queue pair (QP) and completion queue (CQ) with mlx5 direct verbs, but put the send queue, the CQ and the doorbell records in GPU memory
  - map the NIC's doorbell page into the GPU's address space
  - connect to the peer, register buffers and exchange keys
- **Per operation, on a GPU thread:**
  1. reserve a send-queue slot
  2. write the 64-byte work request (opcode, remote address + key, local address + key, length)
  3. release fence
  4. update the doorbell record and ring the doorbell (a PCIe write from the GPU to the NIC)
- **The NIC** reads the work request from GPU memory, moves the data, and writes a completion entry into the CQ in GPU memory. GPU threads poll it there, which is cheap because it's in HBM.

**Why GIN depends on NCCL:** GIN is NCCL's API. NCCL supplies everything GDAKI alone does not:
- communicator bootstrap and rank addressing
- NIC selection per GPU
- QP creation and connection per peer and context
- collective memory registration with remote-key exchange (windows)
- signal, counter and barrier resources
- the choice of backend (GDAKI, Proxy, GPI, EFA-GDA)
- the device functions themselves: header-only templates compiled into your kernel, so building only needs `nvcc` plus `-lnccl` ✅ example Makefile

Inside, NCCL bundles a standalone open-source (BSD-3) implementation of DOCA GPUNetIO, host and device side, in `$D/src/nccl/src/transport/net_ib/gdaki/doca-gpunetio/`. It uses that copy by default and switches to an installed DOCA SDK when `DOCA_SDK_LIB_PATH` is set ✅ `doca_sdk_wrapper.h`. Our GIN-GDAKI runs on Eos used the bundled copy.

### 1.1 Layer map of RDMA approaches for remote → local KV

```
L5  KV-transfer frameworks   NIXL (agents; DRAM/VRAM)                     FlexKV remote tier
                               | backends: UCX, GPUNetIO plugin, Mooncake    | uses Mooncake TE
L4  Communication libraries  NCCL GIN           NVSHMEM            UCX                Mooncake TE
                             GDAKI | Proxy      IBGDA | proxy      host | GPU device  host API
                               |       |          |       |          |       |          |
L3  GPU-initiated verbs      DOCA GPUNetIO      NVSHMEM's own      UCX rc_gda           |
    (GDAKI)                  (bundled in NCCL,  IBGDA code           | (on DOCA         |
                             NVSHMEM 3.7+, UCX    |                  | GPUNetIO)        |
                             or DOCA SDK)         |                  |                  |
                              ^ raw GDAKI (us)    |                  |                  |
L2  CPU verbs                libibverbs + mlx5 provider (+ mlx5dv / DevX)   <- CPU verbs (us), perftest
      runtime use:           CPU verbs, GIN-Proxy, NVSHMEM proxy, UCX host, Mooncake: every operation
                             L3 users: setup only (create QPs and register memory), then the GPU posts directly
L1  Drivers                  mlx5_ib (RDMA core) . nvidia + nvidia_peermem or dma-buf (= GPUDirect RDMA) . gdrdrv (GDRCopy)
L0  Hardware                 ConnectX-7 <-> PCIe switch <-> GPU HBM / host DRAM ;  InfiniBand NDR fabric
```

| Approach | Level | Runtime path | Who posts | Remote host memory as source? | Peers | Role for us |
|---|---|---|---|---|---|---|
| **CPU verbs** | L2 | libibverbs → NIC | CPU thread | Yes, any registered memory | Any; connection set up out of band | Transport #1 (reference) |
| perftest | L2 tool | libibverbs | CPU | Yes | One pair | Measuring tool (done) |
| **Raw GDAKI** | L3 | GPU writes work request, rings doorbell | GPU threads | Yes | Any, including CPU-only memory servers | Transport #4 (candidate) |
| **GIN-GDAKI** | L4 on L3 | NCCL GIN → bundled DOCA GPUNetIO | GPU threads | Yes: a `HOST_NUMA` window on a GPU rank | Fixed NCCL communicator of GPU ranks | Transport #3 |
| **GIN-Proxy** | L4 on L2 | NCCL GIN → CPU proxy → libibverbs | CPU proxy thread | Yes, same as GIN-GDAKI | Same | Transport #2 |
| NCCL host RMA (`ncclPutSignal`) | L4 on L2 | stream-ordered, CPU proxy | CPU | No (put only; host buffers unsupported) | Communicator | Remote-GPU writes only |
| NVSHMEM IBGDA | L4 with its own L3 (3.7+ also a `gpunetio` transport on DOCA GPUNetIO) | GPU posts via NVSHMEM's IBGDA code | GPU threads (a CPU thread rings the doorbell in CPU-assisted mode) | Only a GPU-owning PE's: host memory joins through the collective `nvshmemx_buffer_register_symmetric`, same size on every PE; GPU-free KV storage cannot take part | All PEs of one statically launched job, one GPU each | Not planned: same NIC path as raw GDAKI, coarser completion ([rdma-101.md](rdma-101.md) §4.2) |
| UCX | L4 | libibverbs (host API); device API (1.20+) on its `rc_gda` transport, built on DOCA GPUNetIO | CPU (host API); GPU (device API: put and remote atomic add; no get yet, openucx/ucx#12466) | Host API: yes. Device API: no get, and the peer must also run `rc_gda` (a GPU node, from the code) | Dynamic | Through NIXL ([rdma-101.md](rdma-101.md) §4.3) |
| Mooncake TE | L4 on L2 | libibverbs, multi-NIC | CPU | Yes | Dynamic | What FlexKV uses today |
| NIXL | L5 | UCX, GPUNetIO plugin, Mooncake, … | CPU (host API); GPU (device API puts; device get is a placeholder, ai-dynamo/nixl#2771 and #2587 open; GPUNetIO plugin kernels) | Yes (DRAM → VRAM READ, host API) | Dynamic agents | Production candidate ([rdma-101.md](rdma-101.md) §4.4) |
| FlexKV remote tier | L5 | Mooncake → local DRAM → H2D | CPU; two hops | Yes, but staged in local memory | Dynamic | Status-quo reference |

**Patterns that work on top of any level:**
- pull (READ/get) vs push (the owner WRITEs/puts)
- one work request covering many pages: scatter-gather lists, or mlx5 UMR / indirect keys (L2/L3 features)
- striping one GPU's fetch across peer GPUs' NICs plus NVLink (NCCL PXN, or GIN + LSA in one kernel)

### 1.2 Raw GDAKI vs GIN-GDAKI ✅ (from the NCCL 2.32.7 source and the Eos logs)

| Question | Answer |
|---|---|
| **CPU used per operation?** | **Neither,** as long as the GPU rings the NIC's doorbell itself (`GPU_SM_DB`). Both run the same DOCA GPUNetIO code, so they fall back the same way: in AUTO mode (NCCL's default, `NCCL_GIN_GDAKI_NIC_HANDLER=0`), if the doorbell page can't be mapped into the GPU, DOCA switches to **CPU proxy mode**, where a CPU thread rings doorbells (`ncclGinGdakiProgress` drives it in NCCL). Both also need the CPU for CX-7's reliable-doorbell emulation (`NCCL_GDAKI_USE_RELIABLE_DB=1`, via GDRCopy). **On Eos:** completion queues are in GPU memory ("CQ type configured as device") and `mcst=0`. The doorbell mode isn't logged (DOCA only prints with `DOCA_GPUNETIO_LOG` set), so P0-g checks it |
| **Same speed?** | **Yes, for our use.** GIN's `get` = look up the QP and the window's keys, call `doca_gpu_dev_verbs_get(qp, raddr, laddr, bytes, …)`, then one `atomicMax`. Tickets read the same queue index. Bandwidth: identical (line rate). GIN adds tens of nanoseconds per operation (loads, an atomic, coop syncs); that matters only at tens of millions of messages per second, not for our 8–16 large messages per user per request. Configuration matters far more than the layer: GIN's own put rate went from 8.25 (defaults) to ~110 Mpps (tuned) ✅ |
| **Same implementation? Simpler?** | **Same hot path, different setup.** With raw GDAKI we write: NIC choice, memory registration (any memory, including `cudaMalloc` and PyTorch tensors), creating QPs and CQs in GPU memory (the bundled copy has helpers such as `doca_gpu_verbs_create_qp_list_hl`), exporting the doorbell, exchanging QP numbers, LIDs and keys out of band, QP state changes, error handling. The remote side is plain verbs and can be CPU-only. Device code: `doca_gpu_dev_verbs_get/put`, which returns a ticket, plus `poll_cq_at`: short and transparent. With GIN: ~50 lines of host code (communicator, windows, device communicator) plus the device calls, and NCCL does the rest, including signals, counters, barriers, NVLink (LSA) in the same kernel, and other backends. **In short:** raw GDAKI = several hundred more lines of host code, a simpler mental model, fewer constraints. GIN-GDAKI = least code, more concepts, communicator constraints |

**Plan:** build GIN-GDAKI first (P2), then raw GDAKI (P2b) on the same harness, using NCCL's bundled DOCA copy since it is known to work on Eos. Compare bandwidth, latency, CPU use, lines of code and constraints.

### 1.3 DMA-BUF vs nvidia_peermem (101)

Both answer one question: how does the NIC's driver learn which physical pages back a GPU buffer, so the NIC can DMA into it?

- **nvidia_peermem** (the older path, used on Eos): a kernel module that plugs into the "peer memory" hooks of NVIDIA's network driver stack (MOFED). When a program registers a GPU pointer with `ibv_reg_mr`, the NIC driver asks nvidia_peermem to pin and map the GPU pages. It's outside the mainline kernel and tied to MOFED.
- **DMA-BUF** (the standard Linux path): a kernel framework for sharing a buffer between device drivers. One driver *exports* the buffer as a file descriptor; another *imports* it and maps it for its own device's DMA. It started in graphics and video.
  - **For RDMA:** since Linux 5.12, the RDMA stack can register a buffer from such a descriptor (`ibv_reg_dmabuf_mr`, rdma-core ≥ 34). The open-source NVIDIA GPU kernel driver can export GPU memory as one (`cuMemGetHandleForAddressRange(..., CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, ...)`).
  - **NCCL** detects and uses it automatically when the kernel and the open GPU driver support it, so nvidia_peermem isn't needed ✅ NCCL troubleshooting docs.
- **Same data path either way:** the NIC DMAs straight into GPU memory at line rate. Only the setup differs.

**On Eos:** driver 535, kernel 5.15 and MOFED 5.9 give **peermem only**. GIN-GDAKI with dma-buf needs kernel ≥ 6.1 ✅ `deviceapi.rst`.

**What this means for our task:**
1. **GIN buffers must be single allocations.** On Eos, each GIN window must be one cuMem allocation, because multi-segment windows need dma-buf. Pools are sized at startup and can't grow by adding segments (already in the design).
2. **What CPU verbs and raw GDAKI can register.** Through peermem, plain `cudaMalloc` memory (including PyTorch's default allocator) registers fine. Virtual-memory-managed (cuMem/VMM) allocations may not: perftest needed `--cuda_mem_type=0`. So their GPU buffers use `cudaMalloc`, or a single cuMem segment we've tested.
3. **GDAKI's own queues** live in GPU memory, and the NIC reaches them through peermem on Eos. That works, as our runs showed.
4. **Portability:** newer systems (kernel ≥ 6.1 with the open GPU driver) prefer dma-buf and may not ship peermem. Our CPU-verbs and raw-GDAKI code should try dma-buf registration first and fall back to peermem; GIN handles both itself.
5. **Not a blocker on Eos,** but it shapes how we allocate and adds one portability requirement.

---

## 2. What recsys-examples does today ✅

| Topic | What the code does | Where |
|---|---|---|
| Benchmark model | 8 layers, hidden 1024, 4 heads × head_dim 256, BF16, 256 candidates per request, max batch 16 | `examples/hstu/inference/benchmark/*.md`, `inference_benchmark_flexkv.py` |
| One layer | `layer_norm` → `uvqk = SiLU(x·W + b)` (one fused linear, output 4096) → split u, v, q, k → `append_kvcache` (K/V of the **new history tokens** only) → per-layer onload wait → paged `hstu_attn_varlen_func` → `layer_norm(attn) · u` → output linear + residual | `modules/paged_hstu_infer_layer.py:316-440` |
| Attention math | `silu(alpha · q·k) / scaling_seqlen`, masked, times V. **No softmax**, so attention is additive over any split of the keys | `ops/pt_ops/pt_hstu_attention.py:176-177` |
| GPU KV cache | One tensor `[layers, pages, 2, page_size, heads, head_dim]`. Page size is 32 tokens on Hopper (128 on sm100) | `gpu_kvcache_manager.py:52`; `inference_benchmark_flexkv.py` |
| Request flow | lookup → allocate pages → **onboard launched async** → strip cached tokens → embedding lookup of uncached tokens only → 8 layers, each waiting for its layer's KV before attention → offload launched after the forward | `model/inference_ranking_gr.py:136-176`; kvcache manager README |
| Local host onboard | Per layer: `cudaMemcpyAsync` of the user's contiguous host chunks into a double-buffered GPU staging buffer, then a scatter kernel into the pages; per-layer CUDA events | `native_host_kvcache_manager_impl.cpp:393-433` |
| FlexKV | GPU/CPU/SSD tiers. Cross-node reuse through the Mooncake Transfer Engine (CPU-initiated RDMA) and Mooncake Store. Remote and SSD blocks are staged through local CPU memory before reaching the GPU | `third_party/FlexKV` README |
| Kernels on H100 | **Paged:** the CuTe-DSL kernel `hstu_varlen_fwd_90_dsl` (BF16/FP16, causal, page 32 or 64). **Non-paged:** the C++ (CUTLASS) Hopper kernel, used today for training and no-cache inference. The uvqk linear is Triton or `torch.addmm`; `append_kvcache` is CUDA C++ | FBGEMM `hstu/cuda_hstu_attention.py:107-153`, `src/hstu_hopper/` |
| Mask support | **Documented:** causal; target + causal; delta_q (`seqlen_q < seqlen_k`) + causal or no mask; paged inference. **Delta_q + targets is not listed**, but the C++ kernel takes the target split from k's length with a delta offset, so it may work. **Wrapper rules:** targets require causal, and `max_seqlen_q ≤ max_seqlen_k` | FBGEMM README §3; `cuda_hstu_attention.py:865-876`; `src/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:930-936`, `seq_len.h:91` |
| Published results | L20: KV cache + CUDA graphs 1.3–2.6× end to end. RTX PRO 6000: GPU-hit 1.4–2.5× over recompute at 8k–16k tokens; **CPU-hit only 1.2× at 16k** | benchmark READMEs |
| Container | Base image `nvcr.io/nvidia/pytorch:26.07-py3`, the image already imported on Eos | `docker/Dockerfile:1` |

---

## 3. Workloads (agreed)

| Workload | History | New history tokens | Candidates | Data moved |
|---|---|---|---|---|
| **R** (read) | L tokens, KV cached remotely for all layers | none | C > 0, computed, never cached | read L tokens' KV |
| **W** (write) | prefix of P ≥ 0 tokens, KV already in local GPU memory (staged before timing). **P = 0 is a fresh sequence** | S, computed now | C ≥ 0, never cached; **C = 0 allowed** | write S tokens' KV |
| **R+W** (later) | prefix read from remote | S, computed and written | C ≥ 0 | both |

- **In W with P > 0, the prefix must be local.** The new tokens attend to it. Reading it remotely is the R+W pipeline, which comes later.
- **W with P = 0** computes a whole history from scratch and writes all its KV. That is "recompute, then repopulate the cache": the same compute as R's recompute baseline, plus the write.
- **W with C = 0 is a "refresh" request.** It prepares a user's KV ahead of time so the next ranking request finds it cached.

**W in numbers** (🧮 `cost_model.py --workload write`; batch 1, η 50%, one NIC):

| Prefix P | New S | Candidates C | KV to write | Compute | W/C per layer | Write finishes after the forward: per-layer writes / one bulk write |
|---|---|---|---|---|---|---|
| 0 | 2k | 0 | 64 MiB | 0.486 ms | 2.78 | 0.928 / 1.354 ms |
| 0 | 4k | 256 | 128 MiB | 1.364 ms | 1.99 | 1.515 / 2.708 ms |
| 0 | 8k | 256 | 256 MiB | 3.796 ms | 1.43 | 2.095 / 5.416 ms |
| 0 | 16k | 256 | 512 MiB | 11.995 ms | 0.90 | 1.354 / 10.833 ms |
| 2k | 1024 | 0 | 32 MiB | 0.347 ms | 1.95 | 0.373 / 0.677 ms |
| 16k | 256 | 256 | 8 MiB | 0.649 ms | 0.26 | 0.021 / 0.169 ms |
| 16k | 1024 | 256 | 32 MiB | 1.659 ms | 0.41 | 0.085 / 0.677 ms |

- **Long prefix (≥ 8k), or a fresh sequence of ~16k:** each layer's write hides behind that layer's compute, so only the last layer's write is exposed (up to 8× sooner than one bulk write).
- **Fresh sequences ≤ 8k, and refresh requests with short prefixes:** the NIC is the bottleneck. Per-layer writes still cut the exposed write time 1.5–2.6× compared with one bulk write.

### 3.1 Baseline grid (every baseline, and later every transport)

| Dimension | Values | Why |
|---|---|---|
| History length L (tokens) | 1k, 2k, 4k, 8k, 16k, 32k | The repo's benchmarks span 256–16k; the crossover sits at ~7k–15k; 32k is a stress point |
| Candidates C | 64, 256, 1024 (W also 0) | 256 is the repo's default; ranking requests range from tens to about a thousand |
| New tokens S (W only) | 16, 64, 256, 1024; plus fresh sequences (P = 0, S = L) | Small updates vs whole new histories |
| Batch size B (users per forward) | 1, 2, 4, 8, 16, 32, 64 (128 where memory allows) | Latency at small B; throughput and kernel efficiency at large B |
| Length mix within a batch | Uniform (all users the same L) and skewed (e.g. lognormal, median 2k, p99 16k) | Real batches are uneven; skew stresses padding and CUDA-graph buckets |
| Concurrency | 1 GPU; then all 8 GPUs of a node at once | The remote host's DRAM and PCIe ceiling only shows with 8 |
| Model config | S (3 layers), M (8), D (16) (§14.1) | Depth changes absolute times; width changes the crossover |

**Recorded per cell:**
- latency p50 and p99 (≥ 100 iterations)
- users/s and tokens/s
- achieved TFLOPS (η)
- GPU memory
- transfer GB/s per direction
- CPU core-seconds per request
- SM busy %

**Notes:**
- **Kernel efficiency η rises with batch size** (bigger GEMMs). Recompute therefore gets relatively cheaper at large B, and the fetch/recompute crossover moves to longer histories. The grid measures this; the cost model can't.
- **The local-hit baseline is limited by HBM** at large B × long L (64 users × 16k tokens = 32 GiB of KV). Cells that don't fit are skipped and logged.
- **Size:** the full read grid is 6 × 3 × 7 = 126 cells per baseline. If P1 is time-boxed, run C = 256 first and fill the rest later, logging what was skipped.

---

## 4. Cost model, workload R: fetch vs recompute 🧮

**Per token and per layer** (benchmark config above):
- **KV to move:** 2 × 4 × 256 × 2 B = **4 KiB**, or 32 KiB over 8 layers. One 32-token page is **128 KiB** per layer, contiguous (K block, then V block).
- **FLOPs to recompute it:** 10.5 M for the two linears, plus 2 × 1024 × L for causal attention over a history of L tokens.

**When fetching wins:** only when recompute FLOPs per KV byte exceed the machine balance, η × 989 TFLOPS ÷ 49.56 GB/s. That balance is ≈ 6,000 at η = 30% and ≈ 10,000 at η = 50%, where η is the fraction of BF16 peak the HSTU kernels actually reach. HSTU has 3,600 FLOP/B at 2k tokens and 10,750 at 16k.

**Per user, batch 1, all 8 layers** (the bandwidth columns use rates measured on Eos; `python3 ../tools/cost_model.py` regenerates this table and takes other configs and platforms):

| History L (tokens) | KV per user | Fetch, 1 NIC | Local H2D | Fetch, 8 NICs | Recompute η 50% / 30% | Hybrid (η 50%, 1 NIC) | 256 candidates |
|---|---|---|---|---|---|---|---|
| 2k | 64 MiB | 1.35 ms | 1.20 ms | 0.17 ms | 0.49 / 0.81 ms | 0.36 ms | 0.08 ms |
| 4k | 128 MiB | 2.71 ms | 2.41 ms | 0.34 ms | 1.25 / 2.08 ms | 0.86 ms | 0.11 ms |
| 8k | 256 MiB | 5.42 ms | 4.82 ms | 0.68 ms | 3.61 / 6.02 ms | 2.17 ms | 0.18 ms |
| 16k | 512 MiB | 10.83 ms | 9.64 ms | 1.35 ms | 11.67 / 19.46 ms | 5.62 ms | 0.32 ms |
| 32k | 1 GiB | 21.67 ms | 19.28 ms | 2.71 ms | 41.13 / 68.56 ms | 14.19 ms | 0.60 ms |

- **Hybrid** means recomputing some layers while the rest are fetched; the ideal split gives T_r·T_f/(T_r+T_f). With whole-layer splits it is about 5% worse: 16k → 4 + 4 layers, 5.8 ms; 4k → 6 recomputed + 2 fetched, 0.94 ms.
- **Reading the table:**
  - At **4k tokens and below**, recompute beats any ~50 GB/s path at either efficiency.
  - **The crossover is at 6.9k tokens (η 30%) to 14.8k tokens (η 50%).** Measuring η (P1) decides it.
  - **Above the crossover**, fetching wins by a margin that grows with L, since attention FLOPs grow as L² and KV bytes as L.
  - The **hybrid** beats both pure options at every length, as long as SMs and NIC are both free.
- **Message count is not a limit.** Non-paged, a user is 2 messages per layer (K and V). Paged at 16k, it is 4,096 messages of 128 KiB. Both are far below every transport's measured rate.
- **Throughput view.** Recompute costs GPU time and fetching costs NIC time, which are different resources. In a GPU-bound server, fetching part of the KV raises throughput even where it is slower per request.

**What the model leaves out** (and which way each error goes):
- Recompute also needs embedding lookups for all L history tokens. *Favors fetching.*
- The fetch can start at lookup and hide behind embedding lookup and preprocessing. *Favors fetching.*
- η of the HSTU kernels on H100 is not measured yet (P1). *Either way.*
- When 8 GPUs fetch at once from one remote host, that host must supply ~400 GB/s from its DRAM and PCIe uplinks. *Not measured; could cap fetching.*

---

## 5. The six cases

| Case | Makes sense? | What it is in HSTU terms | Notes |
|---|---|---|---|
| **1** Remote host → GPU, read before attention | Yes | Workload R: an RDMA read from a remote host pool straight into GPU memory; layer l's attention waits for layer l's KV | Already the repo's pattern (start at lookup, per-layer wait); only the source changes. It must beat recompute (§4) |
| **2** GPU → remote host, write after the KV linear | Yes, with a fix | Workload W: persist the new tokens' K/V, per layer. Candidates' KV is never reused | The repo writes after the forward. Hook the write on the pack/append kernel (CUDA C++), not on the KV linear (Triton/cuBLAS). Needs a commit step (below) |
| **3** Remote GPU HBM → GPU, read | Yes between nodes. Within a node, use NVLink instead | Reuse KV in another server's GPU cache, or pull from a producer stage | Between nodes, same NIC math as case 1 |
| **4** GPU → remote GPU HBM, write | Yes | Push KV to the GPU that will serve the user next | GIN put + signal is the native pattern; `ncclPutSignal` from the host also exists. The receiver allocates or owns the destination |
| **5** = 1/3 + wait inside attention | Approved as 5′; fused variants as experiments | Overlap KV arrival with attention | 5′ first; then (i) and (ii) in §5.4 |
| **6** = 2/4 + write issued inside attention | → **6′** | Issue the write as early as possible, with no CPU | Writes are mostly off the critical path (§3). For CPU verbs, "issued from a kernel" means a hand-made proxy, which is just GIN-Proxy |

**5′, in the order to try:**
- **5′a, single stream:**
  1. At request start, a tiny **post kernel** issues every get and stores one ticket per layer, then exits.
  2. Embedding, preprocessing and earlier layers run as usual.
  3. Right before layer l's attention, a tiny **wait kernel** waits on ticket l.

  No side stream, no CPU, attention untouched. Works for GIN-GDAKI, GIN-Proxy and raw GDAKI.
- **5′b, side-stream loader (fallback):** a resident 1-CTA loader on a high-priority stream posts the gets, waits per layer, and sets a per-layer flag that the main stream waits on.
- **5′ for CPU verbs:** the CPU posts the reads at lookup. A poller thread sees each layer complete, makes the NIC's writes visible to the GPU (GDR flush), and sets a flag. The main stream waits on it with `cuStreamWaitValue32` or a 1-thread spin kernel.

**6′:**
- **Non-paged:** a small **pack** kernel copies the new tokens' K and V out of the interleaved uvqk buffer into contiguous blocks, then puts them (2 messages per layer). Fused pack + put is the GIN and raw-GDAKI version.
- **Paged (Mode C):** the same, with `append_kvcache` in place of pack.
- **In both:** a local counter or ticket tells you when the source can be reused, and one commit per request publishes the data. Use a separate GIN context from the read path.
- **CPU verbs reference:** post writes after per-layer CUDA events, or after the forward.

**Committing writes** (any transport):
- **GIN:** `flush` and tickets only say the source can be reused, "not that data has settled in remote memory" ✅ `gin.h`. Commit with a **strong** signal, which settles all earlier puts to that peer, or a VA signal in a window registered with `NCCL_WIN_STRICT_ORDERING`.
- **CPU verbs and raw GDAKI:** post the length/version write only after the data writes' completions arrive (one round trip, off the critical path).
- **Ownership:** a user's KV needs one writer at a time, either by routing on user ID or with a version and compare-and-swap.

### 5.1 Can one kernel start a transfer and a later kernel finish it? ✅

From the NCCL 2.32.7 source (`impl/gin__funcs.h`, `gin/gdaki/gin_gdaki.h`, `gin/proxy/gin_proxy.h`, `core.h`):

- **`put`, `get` and `signal` only post work and return.** The transfer goes on in the NIC (GDAKI) or the proxy thread (Proxy) after the calling kernel exits.
- **Completion is tracked by queue position, in memory that outlives kernels.** `ncclGinRequest_t` is a plain 16-byte value:
  - **GIN-GDAKI:** the ticket is `{peer, sq_rsvd_index}`, the send queue's reservation index. Each context has one QP per peer. `flushAsync(peer)` returns the ticket; `wait(ticket)` polls the completion queue until that slot completes, which on a reliable connection also means everything before it completed. Where the platform needs it (`use_mcst`; **off on Eos**, `mcst=0`), `flushAsync` first posts one ordering operation so data written by gets is visible to the GPU.
  - **GIN-Proxy:** the ticket is `{peer, nextGfdIdx, lastIssuedGet}`, a position in the GPU→CPU descriptor queue; `wait` polls until the proxy has handled it. Transfers are cut into 1 GB chunks.
  - **Raw GDAKI:** `doca_gpu_dev_verbs_get/put` return the ticket directly, and `doca_gpu_dev_verbs_poll_cq_at` waits for it.
  - **`flush()`** is `flushAsync` + `wait` for every peer of the context. It covers everything posted to that context so far, whichever kernel posted it.
- **Reads, split-phase:**
  1. Kernel A: `get` × N, then `flushAsync` per layer; store the tickets in global memory.
  2. Any other kernels.
  3. Kernel B: `wait(ticket)` (acquire), then use the data.
- **Writes, split-phase:**
  - **Local completion** (the source can be reused): a `WeakCounterInc` counter or a ticket.
  - **Remote completion:** a signal at the receiver; a strong signal means all earlier puts to that peer have settled.
- **Rules:**
  1. Same device communicator, context and resource-sharing mode in kernels A and B.
  2. Separate contexts for the read and write paths.
  3. `ginQueueDepth` ≥ operations in flight, so posting never has to wait for completions.
  4. A ticket covers only work posted before it was taken.
  5. Don't put from a buffer that's about to be reused, such as the uvqk buffer.
  6. Confirm the cross-kernel behavior with a P0 micro-test.

### 5.2 Stream priority: deferred to the optimization phase

The things that commonly make streams "misbehave" even with priorities set, to check when we get there ❔:
- **Priority never preempts.** It only reorders thread blocks *waiting* for a free SM slot. A low-priority kernel already filling the GPU still delays a high-priority one until its blocks finish.
- **Limited hardware queues.** Streams share a few hardware work queues (`CUDA_DEVICE_MAX_CONNECTIONS`, default 8). With more busy streams than that, unrelated streams can serialize.
- **CUDA graphs:** priority has to be set on the kernel nodes (`cudaLaunchAttributePriority`), not just on the capture stream.
- **Copies:** copy-engine work (`cudaMemcpyAsync`) is probably not ordered by stream priority. Verify.
- **Framework streams:** PyTorch's stream pool has its own priorities, and other processes (with or without MPS) don't take part in your priorities.

5′a needs no side stream, which avoids most of this.

### 5.3 Local GPU KV modes: non-paged first (agreed)

| Mode | Local GPU KV | Layout | Attention kernel (H100) | RDMA messages per user per layer |
|---|---|---|---|---|
| **A. No local cache** | Per-request K and V buffers (a ring of 2–3 layers, or all 8) | Non-paged: K `[tokens, heads, dim]`, V likewise | C++ Hopper `hstu_attn_varlen_func` | 2 (K block, V block) |
| **B. Fixed slots** | One slot per user of max_len tokens × 8 layers; inputs never exceed max_len | Non-paged, per user | Same | 2 |
| **C. Paged pool** (later) | Shared pool of 32/64-token pages + a page table per user, rewritten for our needs | `[pages][2][page][heads][dim]` | Paged CuTe-DSL kernel | 1 per page, or 1 per run of contiguous pages |

**Answers to "is non-paged possible, and is it extra work?":**
- **Non-paged with no cached KV:** yes, the standard C++ Hopper kernel (causal + targets, q = k). That covers **W with P = 0 today, with no extra work**.
- **Non-paged with a history prefix:** this is q shorter than k (delta_q) plus targets, needed for R and for W with P > 0. It is not in the documented list, but the C++ kernel's mask code handles it plausibly (§2). **P1 tests it** against the repo's own reference, `pytorch_cached_hstu_mha`, which implements delta_q + targets.
- **Exact fallback if it fails.** Because HSTU attention has no softmax, two calls give the same result:
  1. q = new tokens + candidates, k = prefix, no mask
  2. q = k = new tokens + candidates, causal + targets

  Use the same `alpha` and an explicit `scaling_seqlen` in both, then add the outputs. The wrapper needs len(q) ≤ len(k) in call 1, which always holds for R (C ≤ L). For W with a short prefix, split q into chunks or use a small batched GEMM for the prefix part.
- **Data placement:**
  - **Single call:** each user's keys must be `[history | new tokens]` contiguous, so the fetch lands at the front of the user's K and V ranges and the new tokens' K and V are copied in after it (small).
  - **Two-call fallback:** no copy is needed.
  - **Writes:** need the pack kernel of 6′, which replaces `append_kvcache`.
- **Extra work vs paged:** small. A correctness test (or the fallback) plus a pack kernel, and no page tables. It also lines up with §5.4, because the fusion experiments need the C++ kernel, which *is* the non-paged path.
- **Paged vs non-paged speed:** unknown. P1 measures both at equal shapes.

### 5.4 Fusing the wait into attention (experiments)

- **Prerequisite (no deadlock):** every get is posted before the attention kernel starts, by the post kernel or the CPU. From then on, progress needs no SMs:
  - GIN-GDAKI / raw GDAKI with the GPU doorbell: the NIC does the rest.
  - CPU doorbell mode, GIN-Proxy, CPU verbs: CPU threads that run independently.

  The attention kernel only has to *detect* completion, so nothing it waits for depends on another kernel being scheduled.
- **The kernel:** FBGEMM's C++ (CUTLASS) Hopper kernel, copied into the POC. A producer warp issues TMA loads of K/V tiles; consumer warpgroups do the matrix math. GIN's device API is header-only, so including it is easy.
- **(i) Wait at the start of attention.** Before the producer's first K/V load, wait until the layer is complete.
  - **One poller:** the first CTA to arrive (picked with an atomic) calls `wait(ticket)` (GIN or raw GDAKI) and sets a ready word with release. The other CTAs spin on that word with acquire. With CPU verbs, the CPU sets the word.
  - **Compare against:** the separate wait kernel (5′a), 5′a inside a CUDA graph, and **PDL** (programmatic dependent launch: attention launches early, its prologue overlaps the wait kernel, and it calls `cudaGridDependencySynchronize()` before loading K/V). PDL may capture most of the gain with minimal kernel changes.
- **(ii) Wait right before each KV tile load.**
  1. Post the gets in tile order, in chunks, one ticket per chunk.
  2. A poller advances a "chunks ready" counter in GPU memory: GIN or raw GDAKI waits on each chunk's ticket, CPU verbs writes the counter.
  3. Before the TMA load of tile t, the producer warp spins until ready ≥ chunk(t), then runs `fence.proxy.async.global` (TMA reads go through the async proxy, while the counter is observed through the generic proxy), then issues the TMA load.

  Consumers are unchanged. This is the max-performance probe.
- **Expected gain:** small while transfer-bound (at most the last layer's attention plus microseconds of synchronization per layer). Larger when per-layer transfer ≈ per-layer compute: the hybrid split, short histories, or batched requests.
- **Correctness:** a data check against the reference on every run, plus a "slow producer" test (delay posting on purpose) to prove the waits really wait.

---

## 6. Predicted best implementation per scenario ❔

| Scenario | Limited by | Best timing | Predicted best transport | Expected on Eos |
|---|---|---|---|---|
| **Remote host → local GPU (read)** | ~49.6 GB/s per GPU (its NIC; its PCIe link is shared, §7.1), and whether fetching beats recompute | Start at lookup; all layers in layer order; 2 messages per user per layer (non-paged); per-layer readiness on the GPU (5′a). Below ~15k tokens, the hybrid split | **GIN-GDAKI ≈ raw GDAKI ≈ CPU verbs** in transfer time (within a few %). GIN-Proxy ≈ CPU verbs but keeps a CPU core busy. GPU-initiated wins on CPU cost and CUDA-graph compatibility | 16k: fetch ≈ 10.8 ms vs recompute ≈ 11.7 ms (η 50%); hybrid ≈ 5.8 ms. 4k: fetch 2.7 ms loses to recompute 1.25 ms; hybrid ≈ 0.94 ms 🧮 |
| **Local GPU → remote host (write)** | CPU cost, time until readable, interference (egress doesn't compete with reads, §7.1) | Per layer from the pack kernel (6′); commit after the last layer | **GIN-GDAKI ≈ raw GDAKI** (no CPU, earliest) > GIN-Proxy ≈ CPU verbs | 1–512 MiB per request (fresh sequences are the big ones). Hidden for long prefixes or fresh 16k; NIC-bound for short fresh or refresh requests (§3) 🧮 |
| **Remote GPU → local GPU (read)** | Between nodes, same as row 1. Within a node, NVLink | Same as row 1 | Between nodes: GIN-GDAKI or raw GDAKI get. Same node: NVLink copy, not RDMA | Same node: 128 MiB in ~0.3 ms at the ~450 GB/s spec |
| **Local GPU → remote GPU (write)** | Time until the remote consumer can start | At production (6′) | **GIN-GDAKI put + signal** (raw GDAKI needs a hand-made flag protocol) | 6–8 µs one-way for small messages; line rate from 16 KB ✅ |

**Confidence:**
- **High** that the transport barely changes transfer time with large messages.
- **Medium** on the fetch-vs-recompute crossover: η is unmeasured, and the embedding-lookup savings are not modelled.

---

## 7. Other remote → local mechanisms suitable for KV

**Within RDMA:** see the layer map and matrix in §1.1.

**Outside RDMA:**

| Mechanism | Bandwidth per GPU | Notes |
|---|---|---|
| **Same-node peer GPU over NVLink** (copy engine, CUDA IPC, NCCL LSA) | ~450 GB/s per direction (spec) | ~9× a NIC; the best "remote GPU" tier on a DGX |
| **Multi-node NVLink** (GB200/GB300 NVL72) | ~900 GB/s per direction | Remote GPU memory with load/store; not on Eos |
| **TCP sockets** (NCCL `NET/Socket` over the 100 GbE `eth3` or IPoIB) | ≤ 12.5 GB/s on `eth3`; CPU copies | Not suitable for KV |

FP8 KV is deferred: it is orthogonal to how the bytes move, and stays a late study item.

### 7.1 The shared PCIe link: what it means

- **One link per GPU.** On DGX H100, each GPU connects to its PCIe switch with one Gen5 x16 link: ~55 GB/s per direction in practice (H2D 55.7, D2H 55.3 GB/s measured ✅).
- **Into the GPU (ingress):** host→GPU copies and NIC→GPU traffic share this link's downstream direction. NIC→GPU traffic is our RDMA reads arriving, or a remote peer writing into our GPU.
- **Out of the GPU (egress):** GPU→host copies and GPU→NIC traffic share the upstream direction. GPU→NIC traffic is our writes, or a remote peer reading our GPU.
- **The two directions are independent** (full duplex).

**So, for your question:**
- **Yes, they limit each other, but neither becomes unusable.** If host→GPU copies take the whole ingress (~55 GB/s), RDMA reads into that GPU get only what's left, and the other way round. When both run, they split ~55 GB/s; how depends on PCIe arbitration (to measure).
- **RDMA alone** reaches 49.6 GB/s (NIC line rate), leaving only ~5 GB/s of ingress for anything else.
- **Reads and writes** (ingress and egress) can each run at full rate at the same time.

**What it means for the design:**
- You can't fetch half from local host memory and half from a remote host to double one GPU's ingress.
- Keep big host→GPU copies (embedding caches, inputs) in mind while KV is being fetched.
- Writes don't take bandwidth from reads.

**P0-h measures:** (a) RDMA read into GPU0 alongside H2D into GPU0; (b) RDMA read into GPU0 alongside RDMA write out of GPU0.

---

## 8. The POC: where and how

**Location:** `repos/recsys-examples/examples/hstu-poc/` inside our clone. It can import from or copy `examples/hstu` and `examples/commons`, with no integration with the repo's managers. The planned layout is in its [README](../README.md).

**Reused or copied:**
- HSTU layer math from `modules/paged_hstu_infer_layer.py`, trimmed, with random weights
- FBGEMM's C++ Hopper non-paged attention (and later the paged one), built from `repos/FBGEMM`; copied into the POC for §5.4
- CUDA graph capture per (batch, length) bucket
- the synthetic request generator from `inference_benchmark_flexkv.py`
- `append_kvcache` (Mode C only)

**Dropped:**
- the KV managers, FlexKV and Mooncake
- embeddings (random embeddings, with the history-embedding cost measured separately)
- serving and AOTI

**Added:**
- local KV Modes A and B non-paged (C later). Buffers come from `ncclMemAlloc` as single cuMem segments (a GIN requirement on Eos) and are also registered as verbs memory regions.
- a remote host pool from `cuMemCreate(HOST_NUMA)` on the KV node
- a static index and a commit word per user
- the pack (+ put) kernel
- four transports behind one interface: CPU verbs, GIN-Proxy, GIN-GDAKI, raw GDAKI
- post and wait kernels (5′a)

**Process layout on Eos:**
- Node A runs the inference ranks, GPU k paired with NIC k.
- Node B runs the KV-storage ranks, one per NIC, each owning a host pool on that NIC's NUMA node.
- GIN needs all of them in one NCCL communicator. Raw GDAKI and CPU verbs don't.

**Build:** inside `pytorch-26.07.sqsh`, the repo's own base image.

---

## 9. Holes in the framing, and status

1. **No recompute or local-tier baselines.** *Open; P1.* Report each result as a percentage of its speed of light.
2. **Naming.** *Resolved* (four names above).
3. **The hybrid compute + load is missing.** *Open; P7.*
4. **Cases 5 and 6 target kernels that cannot call GIN.** *Resolved:* 5′ now, §5.4 experiments on the C++ kernel, 6′ via pack/append.
5. **GIN's membership model** (GPU ranks in one communicator; collective, single-segment windows on Eos). *Accepted for the POC.* Raw GDAKI (P2b) removes it.
6. **"Remote GPU HBM" mixes NVLink and NIC paths.** *Open;* split cases 3 and 4 when we get there.
7. **Writes judged by latency.** *Resolved by workload W,* including P = 0.
8. **Workload and metrics.** *Resolved:* the grid is in §3.1 and the serving metrics in §10 (P5). With no fixed p99 target or real request mix, results are reported as latency–throughput curves (§13).
9. **Per-GPU bandwidth ceiling and the shared PCIe link.** *Explained in §7.1;* P0-h measures it.
10. **FP8 KV.** *Deferred* (orthogonal to transfer).
11. **Correctness pitfalls of hand-written transports** (CPU verbs, raw GDAKI): GDR visibility, PCIe relaxed ordering, registered-memory lifetime, queue depth and credits. *Open.* Data checks on every run.
12. **"Drop the KV manager" can go too far.** *Adjusted:* the POC keeps a minimal static index and a commit step, timed separately.
13. **The numbers are specific to the platform.** *Open.* Rerun `tools/cost_model.py` per platform.

---

## 10. Plan, remote host first

**Status 2026-11-25:** P0–P6 done; final report in [results.md](results.md): the fastest RDMA implementation per
workload (every mechanism × latency option × wait variant, including per-tile waits), the per-request break-even
against recompute for configs S, M and L, serving from a 100 ms p99 target up to saturation, serving on a shared GPU,
and the mechanism choice. P7–P9 start when you say so.

| Step | What | Done when |
|---|---|---|
| **P0** Micro-benchmarks ✅ | (a) `ginGetBW --remote_mem_type host`: tuning flags; 1, 2 and 4 CTAs; 128 KiB and 64 MiB messages. (b) `ginPutBW --remote_mem_type host`. (c) `ib_read_bw`/`ib_write_bw` host↔GPU; all 8 GPUs reading from one remote host. (d) Reads and writes at once. (e) `ib_read_lat --use_cuda`, `ginGetLatency_ping_perf`. (f) Cross-kernel tickets (post in kernel A, wait in kernel B, data check) for GIN-GDAKI and GIN-Proxy. (g) **GDAKI doorbell mode on Eos:** `DOCA_GPUNETIO_LOG=4`, forced `NCCL_GIN_GDAKI_NIC_HANDLER=2`, `top -H` during runs. (h) **Shared PCIe:** RDMA read + H2D into the same GPU; RDMA read + RDMA write on the same GPU. (i) **Green contexts** available on Eos? (one small program; §12) | Ceilings known; §5.1 confirmed; doorbell mode, PCIe sharing and green-context support known |
| **P1** ✅ POC skeleton + baselines **over the grid (§3.1)** | Build FBGEMM HSTU (C++ Hopper + paged). Plain 8-layer HSTU forward with CUDA graphs, non-paged Modes A and B. **Test delta_q + targets** against `pytorch_cached_hstu_mha`, or use the two-call fallback. Baselines: **recompute (η vs batch size)**, local GPU-memory hit, local host H2D, across L × C × B, uniform and skewed batches, 1 and 8 GPUs. Paged vs non-paged attention speed | Baseline tables; η vs B; cost model recalibrated; crossover per batch size |
| **P2** ✅ Workload R × CPU verbs, GIN-Proxy, GIN-GDAKI | Mode A, then B; 5′a (GIN) and CQ + flag (CPU verbs); the grid | Latency and users/s vs L and B, % of speed of light, CPU and SM use, data check |
| **P2b** ✅ Raw GDAKI | DOCA GPUNetIO from NCCL's bundled copy, same harness and grid | Raw vs GIN-GDAKI on bandwidth, latency, CPU, lines of code |
| **P3** ✅ Workload W × transports | P = 0 and P > 0; C = 0 and 256; pack + put (6′); commit; run while P2 traffic flows | Added latency, time until readable, CPU use, interference |
| **P4** ✅ Fused-wait experiments (§5.4) | 5′a vs CUDA graph vs PDL vs (i) vs (ii), on the copied C++ kernel; per-request latency over the grid; the best variants go into P5 | Measured gain per (L, B); correctness under a slow producer |
| **P5** ✅ **Thin serving layer + throughput at p99** | No Triton. Open-loop load generator (Poisson arrivals; L, C drawn from the grid's distributions), request queue, **dynamic batcher** (max batch, max wait), **KV fetch started at admission** (hides behind queueing), CUDA-graph execution per shape bucket, per-request timestamps. Python (asyncio) first; C++ only if CPU overhead shows up | **Max QPS with p99 ≤ SLO** per transport, strategy (fetch or recompute; the hybrid is added in P7) and wait variant (the best from P4); latency distribution per load; resource use |
| **P6** ✅ **GPU vs CPU balance under load** | GPU-initiated transfers cost SM time; CPU verbs and GIN-Proxy cost CPU cores. Under saturation: which wins at a fixed p99; mixing transports (e.g. CPU-initiated when SMs are saturated); SMs reserved for transfer kernels (green contexts) vs CPU cores pinned; sweeps of SM and CPU budgets | Recommended configuration per load regime |
| **P7** Hybrid compute + load | Layer split k chosen per (L, B) from the measured times; run in the serving harness | At least 25% below the best pure option for L ≤ 8k (predicted); split rule per batch size; max QPS at p99 with the hybrid; P6's conclusions re-checked with recompute in the mix |
| **P8** Mode C (paged pool) | Paged layout and kernel; page-granular messages; a local cache with hits | Same metrics as P2/P3/P5 |
| **P9** Remote GPU (cases 3, 4) | Reuse the harness; add same-node NVLink | Same metrics |
| Later | R+W pipeline; FP8 KV; multi-NIC striping; stream-priority tuning | — |

**Why this order:**
- **Baselines first:** they set the bar every transport must beat.
- **Reads (P2), writes (P3), then fused waits (P4):** all three are per-request mechanisms. Doing the fusion before the serving layer lets P5 include the best wait variants.
- **Serving (P5), then the GPU/CPU balance (P6):** P5 decides what matters at a p99 target, and P6 needs its load to be meaningful.
- **The hybrid (P7) comes after the transport work, and before the paged pool (P8),** for three reasons:
  - it is the bigger lever for the core question, whether remote KV pays off below ~15k tokens
  - it needs no paging
  - the paged pool's value depends on how often users repeat. With no real request mix, P8 will use the synthetic user distributions (§14.5)

  P7 runs in the serving harness, so it also re-checks P6's conclusions with recompute in the mix.

**Throughput ceilings per GPU** (users/s; batch-independent; η 50%, one NIC; excludes candidates and embedding) 🧮:

| History L | Fetch only (NIC-bound) | Recompute only (GPU-bound) | Hybrid (both busy) |
|---|---|---|---|
| 2k | 741 | 2,041 | 2,778 |
| 4k | 369 | 800 | 1,163 |
| 8k | 185 | 277 | 461 |
| 16k | 92 | 86 | 178 |
| 32k | 46 | 24 | 70 |

- **With remote KV alone, the NIC caps per-GPU throughput.** The hybrid is the throughput lever as well as the latency one.
- **Per node:** ×8, if the remote host can feed 8 NICs (P0-c).

---

## 11. Still to verify → answered by P0–P6 (2026-11-25; numbers in `results.md`)

- **Kernel efficiency η:** 18–33% at 1k, 32–40% at 4k, ~51% at 16k, 57–58% at 32k (M); grows with L, barely with B. ✅
- **Non-paged masks:** delta_q + targets in the C++ Hopper kernel match the reference (≤ 7e-3); no two-call fallback needed. ✅
- **Cross-kernel tickets** for GIN-GDAKI and GIN-Proxy: work, with data checks and a negative control. ✅
- **GDAKI doorbell mode on Eos:** GPU-SM doorbell supported (forced mode runs at full speed). NCCL's *host-RMA* progress thread still spins a core unless `NCCL_RMA_DISABLE=1`. ✅
- **PCIe sharing:** RDMA read + H2D into one GPU split the ~56 GB/s ingress 28/28; reads and writes are full duplex. ✅
- **GDR ordering:** `GPU_DIRECT_RDMA_WRITES_ORDERING = OWNER (100)` on Eos: the GPU's own kernels see NIC writes in order; no flush needed (data checks pass). ✅
- **Commit in host memory:** a strong signal settles earlier puts into a HOST_NUMA window (the KV storage's CPU sees the data). ✅
- **Large messages:** one context tops out at ~42 GB/s for reads; ≥ 4 contexts needed when several large reads queue per QP. ✅
- **Host DRAM ceiling:** 8 NICs reading one DGX's host memory: 391 GB/s total, no bottleneck. ✅
- **Raw GDAKI build:** NCCL's bundled DOCA GPUNetIO builds standalone in ~1 min; works against GPU-less ibverbs KV storage. ✅
- **PDL** with the copied kernel: works, no measurable gain. `fence.proxy.async` placement for (i): before the first TMA load after the acquire. ✅
- **Green contexts:** work on driver 535 + CUDA 13.3 compat; 8-SM granularity on H100. ✅
- **New, found on the way:** GIN windows need identical sizes on all ranks in 2.32.7 ("elastic GIN"); enroot's PyTorch hook overrides `MASTER_PORT` per job.

---

## 12. Peripheral items (keep in view)

- **Green contexts (SM partitioning, CUDA 12.4+): likely needed, from P6 on.**
  - **Why:** once batches saturate the GPU, a GPU-side transfer kernel competes for SM slots. Green contexts reserve a fixed number of SMs for it, which makes its latency predictable and removes launch-order tricks such as 5′b's. P6 also needs them to sweep "SMs for transfer" vs "SMs for compute".
  - **Not needed for:** 5′a, or the baselines.
  - **Risk:** support on Eos (driver 535 + CUDA 13 forward compatibility) is unknown; P0-i checks it.
  - **If Eos doesn't support them (P0-i), skip them** (your call). P6 then sweeps only CPU-side budgets and transfer-kernel sizes.
- **Stream-priority pitfalls** (§5.2), to check in P6.
- **PDL availability** with the copied attention kernel (P4).
- **Newer platform for cross-checks:** the ASE pre-clusters (newer driver and kernel, dma-buf, Blackwell, CX-8/XDR). About a week of lead time to get access; only needed if we want results beyond H100/CX-7.
- **Benchmark hygiene on Eos:** the fabric is shared, so repeat runs, keep the same GPU–NIC pairs, and consider a reservation for final numbers.
- **Builds:** build on compute nodes inside the container. FBGEMM's HSTU kernels have many template instantiations, so the first build may take an hour or more. Keep build trees on Lustre, but small.
- **Version pin:** keep NCCL at 2.32.7 for the POC. The GIN API is still evolving (some signal names are already deprecated), and the cross-kernel ticket behavior is implementation-dependent.

---

## 13. Decisions (recorded 2026-11-24)

1. **Latency target and request mix: none fixed, so report curves.**
   - **For every configuration:** p50 and p99 latency vs offered load (QPS), the saturation point, and derived "max QPS at p99 ≤ X" for several X.
   - **Load:** first *homogeneous* streams, where every request in a run has the same history length and candidate count, so batching needs no padding and curves stay clean. Then *mixed* streams: Zipf α = 1.5 (as in the repo's benchmark) and a lognormal. Same-size grouping before batching is an option for the mixed streams.
2. **Model configurations:** three, chosen from public practice (§14.1). Embedding is simplified; pre/postprocessing stays normal; the input format is free; cache bookkeeping is naive, always hits, and keeps data distinct per user (§14.2–§14.5).
3. **Remote host:** another physical node, which may or may not have GPUs. All four transports stay in.
   - **GPU-less case:** CPU verbs and raw GDAKI run against a KV storage process that never touches a GPU.
   - **GIN variants** need GPU ranks on the KV storage node, which Eos provides.
4. **Allocations:** up to 2 two-node allocations at once (3 if many nodes are idle, 1 if few). The rule I'll apply before each new one:
   - ≥ 40 idle nodes → up to 3
   - 10–40 → up to 2
   - < 10 → 1

   Allocations may be held while work remains and are released when idle. Each lasts at most 4 h (`batch`/`backfill`; the 24-h `long_runs` partition isn't open to our account), so longer work chains allocations.
5. **Code:** new branches are pushed to `geoffreyQiu/recsys-examples`.
   - **Shallow clone:** the fork's `main` is `c06c587`, not upstream's `ec1b77e`, so the clone fetches full history (`git fetch --unshallow`) before the first push.
6. **Green contexts:** if Eos doesn't support them (P0-i), skip them.
7. **Environment:** see §14.6.

---

## 14. POC design (agreed details)

### 14.1 Model configurations

| Config | Layers | Hidden | Heads × head_dim | KV per token per layer | Basis |
|---|---|---|---|---|---|
| **S** | 3 | 512 | 4 × 128 | 2 KiB | recsys-examples KuaiRand-1K ranking config |
| **M** | 8 | 1024 | 4 × 256 | 4 KiB | recsys-examples inference/benchmark config; the cost model's default |
| **D** | 16 | 1024 | 8 × 128 | 4 KiB | The depth of the "large" variants in Meta's public HSTU configs; head_dim 128 is the most common choice |

- **All three:** BF16, with the repo's prediction head (MLP [512, 8 tasks]).
- **Depth changes absolute times, not the crossover.** Depth (3/8/16) scales bytes and FLOPs together, so it changes absolute times and how finely the hybrid can split, but **not the fetch-vs-recompute crossover**, which is a per-layer ratio. Width does change it 🧮:
  - **S** (hidden 512): 9.4k–17.4k tokens
  - **M and D:** 6.9k–14.8k tokens
- **Public reference points:**
  - **Meta's HSTU configs:** ML-20M / ML-3B have 4 layers × 256 (4 × 64), with "large" versions at 16 layers (8 × 32). Amazon Books has 4 or 16 layers × 64. ML-1M has 2 or 8 layers × 50.
  - **recsys-examples:** KuaiRand 3 × 512 (4 × 128); benchmarks 8–10 × 1024 (4 × 256).
  - **Stress option:** D can go to 24 layers.

### 14.2 Embedding (simplified)

- **Default:** two tables in GPU memory (items, actions) with a plain embedding lookup, a few GB in BF16, plus an input linear to the hidden size.
  - **Cheap and PCIe-free.**
  - **Fair to the recompute baseline:** recompute pays its real embedding cost for history tokens.
- **Option:** bypass the tables (random embeddings) for transfer-only microbenchmarks.
- **Later realism check:** tables in host memory. Their lookups would compete with KV fetches for the GPU's PCIe ingress (§7.1), which is worth measuring once, separately.

### 14.3 Pre- and postprocessing (as in the repo, without dropout)

- **Pre:**
  1. embedding lookup
  2. interleave items and actions for the history
  3. a few contextual tokens (one small linear)
  4. linear to the hidden size
  5. bucketed position encoding
  6. input layer norm

  With caching, cached history tokens are skipped (no embedding, no compute); only candidates, and the new tokens in W, are processed.
- **Post:** output layer norm → candidate positions → MLP [512, 8] → sigmoid. Dimensions are powers of two.

### 14.4 Inputs

Free format: jagged tensors (values + per-user offsets) per feature, matching the varlen layout the HSTU kernels take. No `HSTUBatch`.

### 14.5 Cache lookup and bookkeeping (naive, always hit, distinct per user)

- **Directory:** built at startup for N "warm" users. It maps user → remote slot (K and V blocks per layer) and cached length. A copy lives in GPU memory, so post kernels find offsets without the CPU.
- **Remote pool:** one slot of max_len tokens per user, filled with seeded pseudo-random KV, with a checksum per block for data checks. Example: M at max 16k is 512 MiB per user, so 256 users take 128 GiB on the KV storage node.
- **Requests** draw distinct user IDs per batch (uniformly, or Zipf over users). The NIC and the KV storage's DRAM then see scattered, production-like accesses, never one hot block.
- **W** appends into the user's slot after the cached prefix; slots reset between runs.
- **Lookup cost:** a host dictionary for CPU verbs, a GPU array for the GPU-initiated paths, timed separately.

### 14.6 Environment

- **First try:** the prebuilt `gitlab-master.nvidia.com:5005/devtech-compute/distributed-recommender:devel_latest`, built from the repo's Dockerfile and so based on PyTorch 26.07.
  - **What's not:** whether a compute node can pull the image. That gets tested once at the start of P1.
- **Otherwise:** the NGC `pytorch-26.07.sqsh` we already have, plus a reduced FBGEMM HSTU build: sm_90 only, forward only, only the masks we use (`HSTU_DISABLE_BACKWARD=TRUE` and friends). TorchRec and dynamicemb aren't needed now that embeddings are simplified.
- **Either way:** export the finished environment as a `.sqsh` on Lustre, so later allocations don't rebuild.
