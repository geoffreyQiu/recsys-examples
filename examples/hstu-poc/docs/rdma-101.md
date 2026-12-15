# RDMA 101: a remote read from post to consumer

A remote read moves history K/V from registered host memory on the storage node into GPU memory on the inference node. This guide follows one request from posting through completion, then shows how CPU verbs and raw GDAKI publish progress to attention. [Kernel walkthrough](per-tile-walkthrough.md) · [Measured results](results.md)

## 1. One RDMA read, step by step

**Terms.** A *queue pair* (QP) is one end of a connection. The poster uses its *send queue* (SQ), a ring of 64-byte
slots in memory; each request to the NIC is a *work queue entry* (WQE) in that ring, and the count of WQEs written so
far is the SQ's *producer index*. The NIC reports finished requests as *completion queue entries* (CQEs) in a
*completion queue* (CQ), another ring in memory. A WQE is *signaled* if the NIC must report it with a CQE; the count
of CQEs the poller has read is the CQ's *consumer index*. The *doorbell* tells the NIC that new WQEs are waiting: the
poster stores the producer index in the *doorbell record* (DBR), a word in memory, and writes 8 bytes to the NIC's
*doorbell page* (its UAR, user access region: a page of the NIC's PCIe space mapped into the poster's address space),
an MMIO (memory-mapped I/O) write. Memory the NIC may access is *registered*. It has a local key (`lkey`), which its
owner's WQEs quote, and a remote key (`rkey`), which a peer must quote to reach it.

```mermaid
sequenceDiagram
    participant P as Poster (CPU thread or GPU warp)
    participant S as Send queue and DBR
    participant N as Local NIC
    participant R as Remote NIC
    participant D as Remote host memory
    participant G as Local GPU memory
    participant C as Completion queue
    participant W as Poller (CPU thread or GPU warp)
    P->>S: 1. write the WQEs
    P->>S: 2. DBR = producer index
    P->>N: 2. doorbell (MMIO write)
    N->>S: 3. fetch the new WQEs (DMA)
    N->>R: one read request per WQE
    R->>D: check the rkey, DMA-read (no remote CPU)
    R-->>N: data, up to 4 KiB per packet
    N-->>G: DMA-write into GPU memory (GPUDirect RDMA)
    N-->>C: 4. one CQE per signaled WQE, in order per QP
    W->>C: 5. poll the next CQE
```

**0. Setup, once.** The KV storage registers its host memory for remote reads (`ibv_reg_mr` pins the pages and gives
the NIC their address translation) and sends the requester the address and `rkey`. The requester registers its landing
buffer, which is GPU memory. The NIC reaches it through *GPUDirect RDMA* (the NIC reads and writes GPU memory directly
over PCIe), via the `nvidia_peermem` kernel module, since Eos (driver 535, kernel 5.15) offers no dma-buf path
([CPU verbs](../csrc/verbs_kv.cpp#L527),
[raw GDAKI](../csrc/raw_gdaki.cu#L396)). Each side creates a CQ and a
reliable-connected (RC) QP and moves it through the states RESET → INIT → RTR (ready to receive) → RTS (ready to send),
after exchanging QP numbers and port addresses out of band (the POC starts both packet sequence numbers at 0). Two QP
attributes cap the reads in flight per QP, `max_rd_atomic` on the requester and `max_dest_rd_atomic` on the responder:
16 in both paths (CPU verbs [line 585](../csrc/verbs_kv.cpp#L585) and
[line 604](../csrc/verbs_kv.cpp#L604), raw GDAKI
[line 481](../csrc/raw_gdaki.cu#L481) and
[line 487](../csrc/raw_gdaki.cu#L487)), which is one reason to use several
QPs. After setup the KV storage's CPU does nothing per read.

**1. Post.** The poster writes one WQE per read into the next free SQ slot: a control segment (opcode RDMA READ, the
WQE's index, the QP number, and whether the WQE is signaled), the remote address and `rkey`, and the local address,
`lkey` and length. A one-buffer read fills 48 of the slot's 64 bytes.

**2. Doorbell.** The NIC must not see the doorbell before the WQEs it announces, so a barrier (on the GPU, a release
fence) separates the WQE writes from the doorbell. rdma-core's mlx5 provider (the code behind `ibv_post_send` on the
CPU) then makes two writes, in this order: the new producer index into the DBR, and the last WQE's first 8 control
bytes to the *doorbell register* in the doorbell page. The DBR is the copy the NIC can re-read, so it can recover if a
doorbell write is lost. With *BlueFlame* the poster writes the whole WQE into the doorbell page and the NIC need not
fetch it; the provider does this only when an `ibv_post_send` call posts a single WQE. A chain of WQEs posted in one
call gets one doorbell. GPU posters write a doorbell word made of the QP number and the new producer index instead of
the WQE's control bytes. DOCA GPUNetIO's GPU poster, which raw GDAKI uses (§3), also orders the writes differently: it
rings once right away, before any fence, "to push WQEs to the NIC ASAP" (its comment), then writes the DBR, then rings
again after a release fence, which "will cover for correctness" if the NIC takes its recovery path. NVSHMEM's IBGDA
code (§4.2) writes the DBR first, as the CPU provider does.

**3. The NIC executes.** It DMA-reads the new WQEs (from host memory for CPU verbs, from GPU memory for raw GDAKI) and
sends one read request per WQE. The remote NIC checks the `rkey` and DMA-reads the remote memory itself: nothing runs
on the remote CPU and nothing notifies it. The data come back in packets of up to 4 KiB of payload plus 26 bytes of
headers (30 on a read response's first and last packets), hence the link's 49.68 GB/s payload ceiling
([sol.md](sol.md) §1). The local NIC DMA-writes them into the GPU buffer, not necessarily in order.

**4. Completion.** When a signaled WQE has finished, the NIC writes a 64-byte CQE into the CQ: the WQE's index, the
QP number, the byte count and an *owner* bit (on an error, an error code). On one RC QP, WQEs complete in the order
they were posted, so a CQE for WQE n means that every earlier WQE of that QP has finished and its data are in place.
Nothing orders the completions of different QPs. An unsignaled WQE produces no CQE unless it fails, and its SQ slot
is free again once a later CQE of the same QP has been seen.

**5. Poll.** The poller reads the next CQE slot until its owner bit shows a new entry, then advances its consumer
index; rdma-core also writes the index to the CQ's doorbell record so that the NIC may reuse the slots (the one-entry
GPU CQs of NVSHMEM's IBGDA and UCX ignore overrun instead). `ibv_poll_cq` maps the WQE index back to the caller's
`wr_id`, the 64-bit tag given at posting (the POC's CPU verbs path uses `layer << 32 | step`,
[line 213](../csrc/verbs_kv.cpp#L213)). GPU-side code waits for the CQE of the WQE index
it needs (its *ticket*): raw GDAKI signals every WQE, so DOCA goes straight to the CQ slot that the ticket names and
waits for its owner bit.

### 1.1 Example: one 4 MiB layer, step by step

The six pictures below follow the 16 reads of one layer through steps 0–5 (schematic, with the POC's real sizes):
layer l of a model-M request (8 layers; K and V of 4 heads × 256 dimensions in BF16) for one user with 1,024 history
tokens, fetched by CPU verbs with per-tile waits as in the plain-run measurements ([results.md](results.md) §4).

Every value in the example is one of three kinds: an **input** (the model or the request), an **impl** choice (made by
the POC, and changeable) or an **RDMA limit** (set by the hardware or the protocol). The first table lists them; the
second derives every count from them. A **token's K vector** (or V vector) is its H × d values in one layer. A
**block** is one user's K, or V, in one layer: L tokens stored together in one place. A **chunk** is part of a block,
and one chunk is one RDMA READ.

| Symbol | Meaning | Value | Type | Set in |
|---|---|---|---|---|
| ℓ | model layers | 8 | input | model M ([line 46](../hstu_poc/model.py#L46)) |
| H | attention heads | 4 | input | model M (same line) |
| d | head size (values per head) | 256 | input | model M (same line) |
| b | bytes per value (BF16) | 2 | input | [line 33](../hstu_poc/model.py#L33) |
| B | users per request | 1 | input | the request |
| L | history length per user (tokens) | 1,024 | input | the request |
| — | each block sits in one contiguous range of memory, in the pool and in the GPU buffer | — | impl | [line 279](../hstu_poc/kvsource.py#L279) |
| T₀ | default chunk size (tokens) | 128 | impl | `HPOC_TILE_ROWS` ([line 307](../hstu_poc/kvsource.py#L307)) |
| — | chunk size rounded up to a multiple of 64 tokens | 64 | impl | [line 308](../hstu_poc/kvsource.py#L308) |
| R_max | most reads per request | 2,048 | impl | [line 302](../hstu_poc/kvsource.py#L302) |
| M_max | largest single read | 1 GiB | RDMA limit | device (`max_msg_sz`) |
| G | memory buffers per WQE (one, so each chunk must be contiguous) | 1 | impl; ≤ G_max | [line 508](../csrc/verbs_kv.cpp#L508) |
| G_max | most memory buffers per WQE | 30 | RDMA limit | device (`max_sge`) |
| N | queue pairs (QPs) per connection | 4 | impl; ≤ N_max | `--nqp 4` in the run scripts ([line 44](../bench/c256/p2t_grid.sh#L44)) |
| N_max | most QPs per NIC | 262,144 | RDMA limit | device (`max_qp`) |
| — | reads dealt to the QPs in turn: read i → QP i mod N | — | impl | [line 205](../csrc/verbs_kv.cpp#L205) |
| — | each layer's reads go to the NIC in one call per QP, one doorbell each | — | impl | [line 229](../csrc/verbs_kv.cpp#L229) |
| Q | send-queue capacity (WQEs per QP) | 4,096 | impl; ≤ Q_max | [line 87](../csrc/verbs_kv.cpp#L87) |
| Q_max | largest send queue | 32,768 WQEs | RDMA limit | device (`max_qp_wr`) |
| size_WQE | WQE slot size (a one-buffer read fills 48 B of it) | 64 B | RDMA limit | NIC format |
| D | most reads in flight per QP | 16 | impl; ≤ D_max | issuing side [line 604](../csrc/verbs_kv.cpp#L604), answering side [line 585](../csrc/verbs_kv.cpp#L585) |
| D_max | most reads in flight per QP that the NIC allows | 16 | RDMA limit | device (`max_qp_init_rd_atom` issuing, `max_qp_rd_atom` answering) |
| P | packet payload size (path MTU) | 4,096 B | impl; ≤ P_max | [line 582](../csrc/verbs_kv.cpp#L582) |
| P_max | largest packet payload (path MTU); every read, of any size, travels in packets of at most this | 4,096 B | RDMA limit | InfiniBand and RoCE (`IBV_MTU_256` … `IBV_MTU_4096`) |
| h | header bytes per packet (+4 B on a read reply's first and last packets) | 26 B | RDMA limit | InfiniBand |
| S_link | link speed (400 Gb/s) | 50 GB/s | RDMA limit | NIC hardware |
| — | every read reports its completion (one CQE each) | — | impl | [line 216](../csrc/verbs_kv.cpp#L216) |
| E | spare completion-queue entries | 16 | impl | [line 499](../csrc/verbs_kv.cpp#L499) |
| CQ_max | largest completion queue | 4,194,303 entries | RDMA limit | device (`max_cqe`) |
| size_CQE | CQE size | 64 B | RDMA limit | NIC format |

The device limits are what the login node's ConnectX-6 reports (`ibv_devinfo -v`); the compute nodes' ConnectX-7
accepts every impl value above, since every run connects with them. An impl value marked "≤ X_max" must stay within that
limit. In the derived values, ⌈x⌉ means x rounded up.

| # | Quantity | Formula | Example |
|---|---|---|---|
| 1 | bytes per token (one K or V vector) | t = H × d × b | 2 KiB |
| 2 | data per layer / per request | 2 × B × L × t; × ℓ | 4 MiB / 32 MiB |
| 3 | blocks per layer | 2 × B | 2 |
| 4 | chunk size (tokens) | C = max(T₀, ⌈ℓ × 2 × B × L ÷ R_max⌉), rounded up to a multiple of 64 | max(128, 8) = 128 |
| 5 | chunk size (bytes), the size of one read | C × t | 256 KiB (≤ M_max) |
| 6 | chunks per block (steps) | k = ⌈L ÷ C⌉ | 8 |
| 7 | reads per layer / per request | r = 2B × k; × ℓ | 16 / 128 (≤ R_max) |
| 8 | reads per QP, per layer / per request | r ÷ N; × ℓ | 4 / 32 (≤ Q) |
| 9 | doorbells per layer / per request | min(N, r); × ℓ | 4 / 32 |
| 10 | most reads in flight | min(D × N, reads per request) | 64 |
| 11 | packets per read / per layer | chunk bytes ÷ P; × r | 64 / 1,024 |
| 12 | payload speed | S_link × P ÷ (P + h) | 49.68 GB/s |
| 13 | link time per layer / per request | data ÷ payload speed | 84.4 µs / 675 µs |
| 14 | CQEs per layer / per request | r; × ℓ | 16 / 128 |
| 15 | completion-queue size requested | Q × N + E | 16,400 (≤ CQ_max; rdma-core rounds it up to 32,768) |

**WQE : chunk : doorbell is not 1 : 1 : 1.** One chunk is one read, which is one WQE, so WQE : chunk is 1 : 1.
Doorbells are fewer: rdma-core rings one per `ibv_post_send` call, and the POC passes each QP's reads of a layer as
one chain (impl), so a layer has min(N, r) doorbells. Here that is 16 WQEs, 16 chunks and 4 doorbells per layer,
4 : 4 : 1 per QP. Posting each WQE in its own call would give 1 : 1 : 1, and rdma-core would then copy each WQE into
the doorbell page (BlueFlame). Below the chunk, the NIC cuts each read into packets of at most P, 64 per chunk here;
packets have no WQE, doorbell or CQE of their own.

No RDMA limit is reached in this example, so every value is set by the inputs and the POC's own choices. The chunk
grows beyond T₀ only when a request would otherwise post more than R_max reads: for model M once B × L passes 16,384
tokens (8 users with 16,384 tokens each get chunks of 1,024 tokens, 2 MiB). The user's slot in the pool is laid out
like the GPU buffer, layer by layer, K then V: for this request each block is 1,024 tokens, so layer l's K block
starts (2l) × 2 MiB and its V block (2l + 1) × 2 MiB into the slot.

![Step 0: setup](figs/rdma-read-0-setup.png)

**Step 0 in the example: what a queue pair is.** A queue pair (QP) is one end of a connection, and it lives in two
places. In host memory it is a send queue that holds up to 4,096 outstanding WQEs
([line 506](../csrc/verbs_kv.cpp#L506)) and a receive queue of the smallest size, unused because reads need no receive
buffers. rdma-core's mlx5 provider sizes the send ring for its largest kind of WQE, so the ring is 1 MiB, 16,384 slots
of 64 bytes, of which a one-buffer read takes one. In the NIC a QP is a context: the peer's QP number and port
address, the next packet sequence numbers (PSNs) to send and to expect, the state and the limits. A reliable-connected
(RC) QP exchanges packets with exactly one peer QP, and the two NICs acknowledge and resend packets themselves, so
each read either completes or reports an error. Each side creates 4 QPs and one CQ for all of them, asked for 4 ×
4,096 + 16 = 16,400 entries: room for a CQE for every WQE the 4 QPs may have outstanding
([line 499](../csrc/verbs_kv.cpp#L499)); rdma-core rounds the ring up to 32,768 entries of 64 bytes. The KV storage's
QPs never post anything; its NIC needs them to accept the reads and answer them. The QP numbers, the pool's address
and `rkey` and the port addresses (LID, GID) travel once over TCP; then each side moves its QPs to INIT (access
rights: local write, remote read and write), RTR (the peer's QP number and address, the path MTU of 4,096 bytes, the
first PSN to expect, 0, and at most 16 reads served at once as the responder) and RTS (the first PSN to send, the
timeout and retry counts, and at most 16 reads in flight as the requester).

![Step 1: post](figs/rdma-read-1-post.png)

**Step 1 in the example.** The request thread walks the layer's steps in order and in each builds one read for K's
chunk and one for V's ([`post_tiled_layers`](../csrc/verbs_kv.cpp#L178)). Chunk k starts 2 MiB − (k + 1) × 256 KiB
into its block, so step 0 reads the last 128 tokens (896–1,023): the attention consumes key blocks from the last to
the first. The remote address is where this user's layer-l K (or V) block starts in the pool plus that offset; the
local address is where the same block starts in the GPU buffer plus the same offset; the length is 262,144 bytes. The
reads go round-robin over the 4 QPs, K0 → QP 0, V0 → QP 1, K1 → QP 2, V1 → QP 3, K2 → QP 0 and so on, so QP 0 gets K0,
K2, K4 and K6, QP 1 V0, V2, V4 and V6, QP 2 K1, K3, K5 and K7, and QP 3 V1, V3, V5 and V7. rdma-core writes each into
the next free slot of its QP's ring: a control segment (opcode RDMA READ, the WQE's index, the QP number, signaled), a
remote-address segment (address and `rkey`) and a data segment (length, `lkey`, GPU address), 16 bytes each, 48 of the
slot's 64. The `wr_id` (layer << 32 | step) stays on the host: rdma-core keeps it next to the slot and hands it back
with the completion (step 5). The whole request posts 128 WQEs, 32 per QP, under 1% of the 4,096 a QP may have
outstanding. The pictures separate steps 1 and 2, but rdma-core does both inside each `ibv_post_send` call, one QP
after the other: QP 0's 4 WQEs and its doorbell, then QP 1's, and so on.

![Step 2: doorbell](figs/rdma-read-2-doorbell.png)

**Step 2 in the example.** A QP's 4 WQEs go to rdma-core in one `ibv_post_send` call, as a chain, so each QP gets one
doorbell for the layer: a barrier, the DBR set to the new producer index (4 higher than before), and the 8-byte write
of the last WQE's first control bytes, which carry its index and the QP number, to the doorbell register. The layer
costs 4 doorbells, 32 bytes of MMIO; PCIe writes are posted, so the CPU does not wait for them. With chains of 4,
rdma-core does not use BlueFlame. Over the request: 32 doorbells. Layer 0 is posted before the graph launch and layers
1–7 right after it (split posting, [results.md](results.md) §3).

![Step 3: the NICs execute](figs/rdma-read-3-execute.png)

**Step 3 in the example.** The NIC fetches the new WQEs, one 64-byte slot each, 1 KiB for the layer, and sends one
read request per WQE. The layer's 16 reads are 4 per QP, below the limit of 16 in flight per QP; over the whole
request each QP holds 32, so at most 16 are in flight and a later layer's reads go out as earlier ones finish. For
each request the KV storage's NIC checks the `rkey` and the range, DMA-reads 256 KiB from the pool and sends them back
as 64 packets of 4,096 bytes. The layer is 1,024 packets: 4 MiB of payload plus 26,752 bytes of headers (26 per
packet, 4 more on each read's first and last packet), 0.6%. At the link's 49.68 GB/s of payload the 4 MiB take 84.4 µs
and the 32 MiB of the request 675 µs; one chunk's payload is 5.28 µs of link time, but the chunks of the 4 QPs share
the link, so each takes longer from its first packet to its last. This NIC writes each packet's payload straight to
its address in GPU memory (GPUDirect RDMA): within a QP the chunks land in posting order, across QPs in no fixed
order. For scale, measured on Eos with perftest's `ib_read_lat` (`results/sol_lat/ib_read_lat.txt`; host memory on
both ends, one QP, one read at a time, typical of 2,000): one 2-byte read takes 3.35 µs from post to completion, one
256 KiB read 11.8 µs.

![Step 4: completion](figs/rdma-read-4-complete.png)

**Step 4 in the example.** All 16 WQEs are signaled, so the NIC writes 16 CQEs, 1 KiB, into the shared CQ. Within a QP
they follow posting order: QP 0 reports K0, K2, K4 and K6 in that order, and its CQE for K4 also means that K0 and K2
have landed. The four QPs are independent, so the CQ interleaves them in the order their reads finish; the picture
shows one possible order.

![Step 5: poll](figs/rdma-read-5-poll.png)

**Step 5 in the example.** The worker calls `ibv_poll_cq(cq, 64, wc)` in a loop; each call returns the new CQEs, up to
64, each with the `wr_id` saved at posting, and the worker splits it into layer and step and counts the chunk
([line 284](../csrc/verbs_kv.cpp#L284)); the WQE's slot is free again. Step k of layer l is complete when both of its
chunks are in (2 per user and step), and the layer's progress is the number of leading complete steps. After the first
9 CQEs of the picture's order the counts of steps 0–7 are 2, 2, 2, 2, 1, 0, 0, 0: the progress is 4, and the attention
may already use tokens 512–1,023. The worker stores that count, tagged with the request's sequence number, into layer
l's progress word in GPU memory, and once all 8 steps are in it stores 0x7fffffff, which means complete; §2 and §3
explain how the attention sees the word.

| Work per layer and per request | Layer l | Request (8 layers) |
|---|---|---|
| WQEs written by the CPU | 16 (48 B each, in 1 KiB of slots) | 128 (6 KiB, in 8 KiB of slots) |
| Doorbells (8-byte MMIO writes) | 4 | 32 |
| Read requests on the link | 16 | 128 |
| Data packets | 1,024 | 8,192 |
| Data | 4 MiB | 32 MiB |
| Link time at 49.68 GB/s | 84.4 µs | 675 µs |
| CQEs (64 B each) | 16 (1 KiB) | 128 (8 KiB) |

Per layer the CPU writes 768 bytes of WQEs and 32 bytes of doorbells, and the NIC 1 KiB of CQEs: under 0.05% of the 4
MiB of data, so the link, not the posting, sets the time of the request. Raw GDAKI moves the same reads with the same
kind of WQEs, doorbells and CQEs, but its rings live in GPU memory and GPU threads post and poll them (§3).

The data are now in GPU memory. The attention still has to learn that, and see them.

## 2. The syncing a consumer needs

CUDA's stream and event dependencies do not see NIC writes into GPU memory. For a kernel to use RDMA-written data
safely, six things must hold:

1. **Wait for the completion, not for the data.** Only a completion guarantees that the data are in place; polling
   the last byte is not enough, since a read's bytes land in any order. With several QPs, a step of chunks (one chunk per segment at the same distance
   from the segment's end; [per-tile-walkthrough.md](per-tile-walkthrough.md) §2) is done when every QP that carries part of it has completed its last WQE of the step.
2. **The data must be visible to the consuming kernel.** CUDA reports per GPU whether its own kernels, once they have
   learned of a completion, also see the data the NIC wrote before it:
   `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING`. On Eos it is `OWNER` (100): the owning GPU's kernels do, so
   nothing is flushed. With `NONE`, a flush (`cuFlushGPUDirectRDMAWrites`, or a read-back by the NIC, as NVSHMEM's
   IBGDA transport does after gets) must come between the completion and the progress-word write (item 3). `OWNER`
   covers only kernels on the owning GPU, not the CPU or other GPUs. In CPU verbs the consuming kernel learns of the
   completion from a word that the CPU stores into GPU memory once it has seen the CQE (§3): the data come from the
   NIC and the word from the CPU, and that the data are in GPU memory before the word lands is tested rather than
   documented ([per-tile-walkthrough.md](per-tile-walkthrough.md) §8).
3. **A progress word, written with release and read with acquire.** Whoever sees the completion writes a word after
   it with release semantics (`st.release` on the GPU; on the CPU `__atomic_store_n(…, __ATOMIC_RELEASE)`, or a
   release fence before a plain store); the consumer reads the word with `ld.acquire` before it reads the data. The
   scope must contain both writer and reader: `.gpu` when both run on this GPU, `.sys` when the CPU (or another GPU)
   writes or reads the word. The word carries the request's tag (`seq << 32 | steps landed`), or it is reset for each
   request, so that a request never acts on its predecessor's progress. A tagged word must never show the sequence
   number of one request with the steps of the request before it. CPU verbs writes its word in GPU memory with one
   8-byte store from the CPU (§3); that this store never shows such a mix is, like the ordering of item 2, tested
   rather than documented.
4. **A proxy fence before TMA.** The attention loads K/V tiles with TMA (the Tensor Memory Accelerator, Hopper's
   bulk-copy unit). TMA reads memory through the *async proxy*, which the acquire alone does not order, so after the
   acquire the thread that issues the load runs `fence.proxy.async.global`.
5. **Buffer reuse.** The next request may overwrite the landing buffer and the progress words only once this
   request's attention has read them. Plain runs (one request at a time, [results.md](results.md) ) wait on the
   host between requests (`--isolated`, [line 265](../bench/grid.py#L265)); the
   serving ring  gives every request in flight its own KV slot.
6. **Errors.** A failed read always produces an error CQE, and the QP then fails every later WQE. A consumer that
   spins on a progress word needs a way out, and the POC has none. In CPU verbs the worker stops at the error CQE, and
   the attention spins forever (with the relay option of §3, the relay kernel too). Raw GDAKI publishes the failed
   step as landed, because DOCA's wait discards the error, so only the data check at the end of a grid point catches
   it; DOCA then stops advancing that CQ's consumer index, so raw GDAKI also hangs once a later read on that QP is a
   full CQ ring (4096 entries) past the failed one. A production path must handle errors.

Without a spinning consumer there are two other ways: the host waits for the completion and then launches the work
that uses the data (the only ordering the GPUDirect RDMA guide documents for every GPU), or a stream waits on a
memory word (`cuStreamWaitValue32/64`, or a memory-operation node in a CUDA graph). Both order whole kernels, so they
serve waits per layer, not waits per tile inside a running attention kernel.

## 3. Who does each step in CPU verbs and raw GDAKI

Both paths with per-tile waits, as run in the report (their options: [implementation guide](../plain/README.md)). Sequence
diagrams of one request: [CPU verbs](figs/per-tile-verbs.png), [raw GDAKI](figs/per-tile-raw.png).

| Step | CPU verbs, per-tile | Raw GDAKI, per-tile |
|---|---|---|
| Queues | libibverbs: RC QPs (4 in the runs) sharing one CQ ([line 499](../csrc/verbs_kv.cpp#L499)); rings and doorbell records in host memory | DOCA GPUNetIO (NVIDIA's GPU-callable verbs; the copy bundled with NCCL): per QP an SQ, a CQ and a DBR in GPU memory; the NIC's doorbell page mapped into the GPU |
| Post and doorbell | CPU request thread, inside `ibv_post_send`: one chained call, and so one doorbell, per layer and QP ([line 229](../csrc/verbs_kv.cpp#L229)). With split posting, as run, layer 0 goes before the graph launch ([`pre_replay`](../hstu_poc/kvsource.py#L458)) and layers 1 to n−1 right after it ([`post_replay`](../hstu_poc/kvsource.py#L485) → [`post_rest`](../csrc/verbs_kv.cpp#L746)). The request thread posts only while the worker thread is idle; otherwise the worker posts every layer when it takes the job | GPU post kernel, one warp per QP: [reserve](../csrc/raw_gdaki.cu#L284) SQ slots, [write](../csrc/raw_gdaki.cu#L307) the WQEs, then lane 0 marks them ready and [submits](../csrc/raw_gdaki.cu#L321): an early doorbell (relaxed MMIO store, no fence), the DBR (relaxed system-scope store), then `fence.release.gpu` and the doorbell again |
| Completion | CPU worker thread: `ibv_poll_cq` on the host CQ, counting CQEs per layer and step ([line 278](../csrc/verbs_kv.cpp#L278)) | Publisher (lane 0 of the post kernel's last warp): once every QP warp has posted layer l, waits on each QP's ticket for the step in the GPU-memory CQ ([line 345](../csrc/raw_gdaki.cu#L345)) |
| Publish | Worker: `prog_gdr[l] = seq << 32 \| steps` in GPU memory, through a GDRCopy mapping (below): a release fence, one aligned 8-byte store ([line 264](../csrc/verbs_kv.cpp#L264)), then an `sfence`, the x86 store fence ([line 265](../csrc/verbs_kv.cpp#L265)) | Publisher: `prog[l] = seq << 32 \| steps` in GPU memory with `st.release.gpu` ([line 249](../csrc/raw_gdaki.cu#L249)) |
| Consume, per K tile | Attention: `ld.acquire.sys` of that word and a tag check (mode 4, [line 539](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L539)), proxy fence, TMA load; the acquire and the fence are skipped when an earlier check already covers the tile | Attention: `ld.acquire.gpu` of `prog[l]` and a tag check (mode 5, [line 519](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L519)), proxy fence, TMA load; skipped likewise |
| Between requests | Nothing: the tag tells requests apart; the request graph runs only [`seq_inc`](../csrc/kvutil.cu#L92) before the forward ([line 501](../hstu_poc/kvsource.py#L501)) | Nothing: the tag tells requests apart |

**Raw GDAKI runs a GPU helper kernel, CPU verbs runs none:** in raw GDAKI the helper does all of the RDMA work; in CPU
verbs the CPU does all of it, down to writing the progress word into GPU memory.
- In **raw GDAKI** the helper *is* the RDMA engine: the post kernel posts, rings the doorbells, polls the completions
  and publishes. It runs in its own two-node graph on its own high-priority stream, launched from C++ just before the
  request graph ([line 578](../hstu_poc/kvsource.py#L578)), so the
  first reads leave before the request graph starts.
- In **CPU verbs** the completions arrive in a host-memory CQ that a CPU thread polls, and that thread, the worker,
  also writes the progress word into GPU memory. It does so through *GDRCopy*, a library and kernel driver that maps
  GPU memory into a CPU process through *BAR1*, the GPU's PCIe memory window. The mapping is *write-combined*: the CPU
  gathers stores to it in a write-combining buffer and sends them to the GPU as PCIe writes, in no fixed order with
  its other stores, until a fence such as `sfence` drains the buffer, so the worker's `sfence` sends each word at
  once. Once per engine, [`VerbsKV::enable_gdr_progress`](../csrc/verbs_kv.cpp#L616)
  allocates a 64 KiB GPU page, aligned as `gdr_map` needs, sets `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS` on it (CUDA's
  memory operations on the page then synchronize with accesses through BAR1), zeroes it, pins it (`gdr_pin_buffer`)
  and maps it for the CPU (`gdr_map`); layer l's word sits at byte 8·l. Acting on the word relies on the two
  orderings of §2 (items 2 and 3) that are tested rather than documented.
- **Options of CPU verbs' progress path** (the full list: [per-tile-walkthrough.md](per-tile-walkthrough.md) §7),
  each measured in [C256 transport measurements](../results/bf16/c256/transport/transport-comparison.csv) against the implementation above (level t4s there):
  - **The one-read relay** (level t2): the worker writes its word only to pinned host memory, `prog_host[l]`. A
    one-thread relay kernel on a side branch of the request graph reads that word over PCIe (volatile load, then
    `__threadfence_system()`) and writes `tsteps[l]` in GPU memory with `st.release.gpu`
    ([line 171](../csrc/kvutil.cu#L171)); the attention polls
    `tsteps[l]` with `ld.acquire.gpu` (mode 3,
    [line 558](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L558)). A graph
    node zeroes `tsteps` every request ([line 504](../hstu_poc/kvsource.py#L504)),
    and the graph joins the side branch at its end (sequence diagram:
    [CPU verbs with the relay option](figs/per-tile-verbs-relay.png)). Latency change: CPU verbs per-tile is faster
    at 4 of the 24 cells, by 2.2–2.9% (S 0.5k and 1k, M and L 0.5k, one user; up to 22 µs, L, one user, 0.5k), and
    ties at the other 20.
  - **The attention reading the host word** (level t3): the worker writes only `prog_host[l]`, and the attention
    polls it directly, without a relay, so every poll of its load warp is a PCIe read. Latency change: slower at 14
    of the 24 cells, by up to 14.3% (L, one user, 0.5k: 108 µs) and 9.6% (S, eight users, 0.5k), and a tie at the
    other 10 (within 0.4%).
  - **The GPU-scope acquire** (level t4): the attention reads the same word in GPU memory with `ld.acquire.gpu`
    (mode 5, raw GDAKI's wait). The PTX memory model does not specify that a GPU-scope acquire synchronizes with a CPU
    thread's store (§2, item 3), so this option rests on the tests. Latency change: a tie at all 24 cells (from 0.9%
    faster at S, one user, 1k to 0.6% slower at L, one user, 0.5k).
- **`post_replay` posts layers 1 to n−1.** It is the second half of the posting: `ibv_post_send` writes the WQEs
  and rings the doorbell itself. The posting is split so that the graph launch does not wait until every layer has
  been posted: posting every layer before the launch (level g4s) delays the launch by 2–84 µs; latency change: slower
  at 2 of the 24 cells (S, one user, 0.5k: 1.6%, 3.2 µs; M, one user, 0.5k: 1.1%, 6.5 µs) and a tie at the other 22
  (within 0.5%) ([C256 transport measurements](../results/bf16/c256/transport/transport-comparison.csv)).
- **Who rings raw GDAKI's doorbell** is chosen by DOCA when the QPs are created. The POC asks for `AUTO`
  ([line 411](../csrc/raw_gdaki.cu#L411)), which picks
  GPU-rung doorbells if the NIC's doorbell page can be mapped into the GPU, and a CPU proxy otherwise. A CPU proxy
  needs a thread that drives it, which the POC never starts. On Eos `AUTO` picks GPU-rung doorbells: raw GDAKI's
  reads complete although no proxy thread runs. Forcing them in NCCL GIN (GPU-Initiated Networking, NCCL's device
  API; `NCCL_GIN_GDAKI_NIC_HANDLER=2`) also ran at full bandwidth.

## Sources

Checked on 2026-11-26 and 2026-11-27.
- rdma-core master (67.0 in development; v66.0, the latest release, has the same `qp.c` and `cq.c` code, but its
  `ibv_reg_mr(3)` lacks the ordering-semantics section): `providers/mlx5/qp.c` (barrier, doorbell record, doorbell,
  BlueFlame), `providers/mlx5/cq.c` (owner bit, WQE index, consumer index), man pages `ibv_reg_mr(3)` (ordering
  semantics) and `ibv_modify_qp(3)` — [github.com/linux-rdma/rdma-core](https://github.com/linux-rdma/rdma-core).
- CUDA 13.5: [GPUDirect RDMA guide](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html) §3.7;
  `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING` in the driver API; PTX ISA 9.5 (memory scopes, async proxy).
- DOCA GPUNetIO as bundled in NCCL 2.32.7 (`src/transport/net_ib/gdaki/doca-gpunetio`): `doca_gpunetio_dev_verbs_qp.cuh`
  (submit, doorbell), `doca_gpunetio_dev_verbs_cq.cuh` (poll), `doca_gpunetio_high_level.cpp` (the `AUTO` handler
  choice).
- NVSHMEM 3.8.0: [documentation](https://docs.nvidia.com/nvshmem/api/latest/),
  [performance guide](https://docs.nvidia.com/nvshmem/release-notes-install-guide/best-practice-guide/performance.html),
  source tag [v3.8.0-0](https://github.com/NVIDIA/nvshmem/tree/v3.8.0-0) (`ibgda.cpp`, `ibgda_device.cuh`,
  `gdaki_device.cuh`, `env_defs.h`);
  [IBGDA blog](https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async/)
  (2022); [GDA-KI blog](https://developer.nvidia.com/blog/doca-gpunetio-gda-ki-unified-gpu-networking/) (October 2026).
