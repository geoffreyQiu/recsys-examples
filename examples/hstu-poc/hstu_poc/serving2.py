"""Overlap-optimized serving: each strategy on its own, scheduled for the most throughput within a latency SLO.

Remote fetch (FetchServer):
- Every request gets a KV slot in a ring inside the transport window, and its transfer is posted the moment it gets
  a slot (on arrival when slots are free), so the NIC always works on the queue in arrival order while earlier
  requests compute. One transfer per request, every layer posted at once and split in chunks over all queues.
- Compute batches are formed from the oldest posted requests whose data has landed, or will have landed by the time
  the GPU gets to them (a FIFO model of the NIC at its nominal rate); with an idle GPU the oldest request starts at
  once, and its per-layer waits overlap its own transfer. Up to `depth` batches are queued on the GPU, the next one
  formed when the GPU is about to free up, so the GPU never idles between batches.
- One CUDA graph per batch size B, replayed for any group of consecutive slots: K/V are the whole ring, the
  attention's cu_seqlens_k and the candidates' row indices are device tensors rewritten before each replay, and the
  per-layer waits read the batch's last request's tickets (GDAKI) or sequence number (CPU verbs). Completion is in
  order per queue, so the last request's layer-l completion implies every earlier request's.
Recompute (RecomputeServer): dynamic batching to the largest power-of-two batch whose compute fits half the SLO,
  `depth` batches queued, the next one formed when the GPU is about to free up.
Both: graphs replayed once before serving; latency = arrival -> output ready; sampled data checks for fetch.
"""
import time
from collections import deque

import numpy as np
import torch

from .kvsource import VerbsKVSource, side_stream
from .model import Batch
from .serving import thread_cpu


def pow2_floor(n):
    return 1 << (int(n).bit_length() - 1)


class Ring:
    """Per-request KV slots: per layer a K block and a V block of n_slots x R rows (R = L + C: the history rows, then
    the candidates' rows written by the forward). Slot s = rows [s R, (s+1) R) of every block."""

    def __init__(self, cfg, window, L, C, n_slots):
        self.cfg, self.L, self.C, self.R, self.n = cfg, L, C, L + C, n_slots
        self.row = cfg.hd * 2                                  # bytes of one token's K (or V), all heads
        self.blk = n_slots * self.R * self.row
        need = cfg.layers * 2 * self.blk
        if need > window.numel():
            raise torch.cuda.OutOfMemoryError(f"ring of {n_slots} slots needs {need / 2**30:.1f} GiB")
        self.window = window
        self.views = []
        for l in range(cfg.layers):
            k = window[(2 * l) * self.blk:(2 * l + 1) * self.blk].view(cfg.dtype).view(n_slots * self.R, cfg.heads, cfg.head_dim)
            v = window[(2 * l + 1) * self.blk:(2 * l + 2) * self.blk].view(cfg.dtype).view(n_slots * self.R, cfg.heads, cfg.head_dim)
            self.views.append((k, v))

    def kv(self, l):
        return self.views[l]

    def plan(self, s, user, chunks):
        """Segments [remote, local, bytes, user] of slot s's transfer (user's history in the store), layer by layer;
        each K and V block in `chunks` pieces so every layer spreads over all queues. Returns (segs, layer_ptr)."""
        L, row = self.L, self.row
        store_slot = self.cfg.layers * 2 * L * row
        rows_per = -(-L // chunks)
        segs, lp = [], [0]
        for l in range(self.cfg.layers):
            for kv in range(2):
                r0 = user * store_slot + (2 * l + kv) * L * row
                l0 = (2 * l + kv) * self.blk + s * self.R * row
                for c in range(chunks):
                    a, b = c * rows_per, min(L, (c + 1) * rows_per)
                    if b > a:
                        segs.append([r0 + a * row, l0 + a * row, (b - a) * row, user])
            lp.append(len(segs))
        return segs, lp


class _Common:
    def _account(self, rec, sizes, n, c0, wall, warmup_s, slo_ms, gpu_ms, extra, observation_s=0):
        c1 = thread_cpu()
        import threading
        me = threading.get_native_id()
        self.cpu = dict(wall_s=wall, main_s=c1.get(me, 0) - c0.get(me, 0), requests=n,
                        other_s=sum(v - c0.get(t, 0) for t, v in c1.items() if t != me))
        rec = np.array(rec)
        kept = rec[rec[:, 0] >= warmup_s]
        lat = kept[:, 1]
        span = max(observation_s, float((kept[:, 0] + kept[:, 1]).max() - warmup_s))
        ok = (lat <= slo_ms / 1e3) & (kept[:, 2] == 0)
        res = dict(lat=lat, achieved=len(kept) / max(span, 1e-9), mean_batch=float(np.mean(sizes)), batches=len(sizes),
                   slo_ms=slo_ms, success=float(ok.mean()), goodput=float(ok.sum()) / max(span, 1e-9),
                   gpu_share=gpu_ms / 1e3 / wall, err_requests=int(kept[:, 2].sum()))
        res.update(extra)
        return res


class FetchServer(_Common):
    def __init__(self, model, cfg, L, C, kind, tr, E, window, pool_bytes, peer=None, n_ctx=4, max_batch=32, depth=2,
                 chunks=2, n_slots=None, nic_gbs=49.4, check_every=8, seed=99, lead_ms=0.5, fetch_stream=None,
                 p4="5a", verify_outputs=False):
        """kind: 'raw' (raw GDAKI), 'gin' (GIN-GDAKI or GIN-Proxy by NCCL_GIN_TYPE), 'verbs' (CPU verbs).
        p4: '5a' = a 1-thread wait kernel before each layer's attention; 'fused' = no per-layer kernels: a 1-thread
        poller on a side branch of each batch graph publishes per-layer ready words (GDAKI: from the batch's newest
        tickets; CPU verbs: relayed from the host flags) and the attention kernel spins on its layer's word."""
        self.model, self.cfg, self.L, self.C, self.kind, self.tr, self.E = model, cfg, L, C, kind, tr, E
        self.peer, self.n_ctx, self.depth, self.lead = peer, n_ctx, depth, lead_ms / 1e3
        self.check_every, self.seed = check_every, seed
        slot_bytes = cfg.layers * 2 * (L + C) * cfg.hd * 2
        cap = window.numel() // slot_bytes
        self.n_slots = int(min(n_slots or 256, cap))
        if self.n_slots < 2:
            raise torch.cuda.OutOfMemoryError("window holds fewer than 2 slots")
        self.ring = Ring(cfg, window, L, C, self.n_slots)
        self.verify_outputs = verify_outputs
        self.split_pending = False
        self.tile = p4 == "t4s"
        if self.tile and kind != "verbs":
            raise ValueError("t4s requires CPU verbs")
        if self.tile:
            self.tr.enable_gdr_progress()
            self.tile_rows = ((max(128, -(-cfg.layers * 2 * L // 2048)) + 63) // 64) * 64
            self.tile_bytes = self.tile_rows * self.ring.row
            self.progress = self.tr.progress_gdr_ptr()
            self.slot_desc = torch.zeros(1, dtype=torch.int64, device="cuda")
            if self.n_slots * cfg.layers > 8192 or cfg.layers >= 128:
                raise ValueError("ring progress does not fit the mapped page or mode")
        if verify_outputs and kind != "verbs":
            raise ValueError("validated serving currently requires CPU verbs")
        self.variant = 0
        self.ref_index = torch.zeros(1, dtype=torch.int64, device="cuda")
        if verify_outputs:
            # A request keeps its candidate IDs when the server chooses a different
            # batch size. Both transport modes replay the same synthetic inputs.
            gen = torch.Generator(device="cuda").manual_seed(seed)
            candidates = torch.randint(cfg.n_items, (self.n_slots, C), generator=gen, device="cuda")
            self.slot_items = candidates.repeat(2, 1)
        self.output_errors = torch.zeros((), dtype=torch.int64, device="cuda")
        self.bytes_per_req = cfg.layers * 2 * L * cfg.hd * 2
        self.t_xfer = self.bytes_per_req / (nic_gbs * 1e9)
        store_users = pool_bytes // (cfg.layers * 2 * L * cfg.hd * 2)
        dev = torch.device("cuda")
        self.lp_cpu, self.segs_cpu, self.segs_dev, self.check_rows = None, [], [], []
        self.alternate = []
        for s in range(self.n_slots):
            user = (s * 7919) % store_users
            pieces = 1 if self.tile else chunks
            segs, lp = self.ring.plan(s, user, pieces)
            if verify_outputs:
                if store_users < 2:
                    raise ValueError("validation needs two distinct source histories")
                alt_segs, _ = self.ring.plan(s, (user + max(1, store_users // 2)) % store_users, pieces)
                self.alternate.append(torch.tensor(alt_segs, dtype=torch.int64))
            t = torch.tensor(segs, dtype=torch.int64)
            self.segs_cpu.append(t)
            if kind != "verbs":
                self.segs_dev.append(t.to(dev))
            seg = t[lp[-2]:lp[-1]]                             # the last layer lands last
            rows = torch.stack([seg[:, 1], torch.clamp(seg[:, 2], max=256 << 10), torch.zeros_like(seg[:, 0]),
                                seg[:, 0] // 8], 1)               # [local, bytes, user 0, store word offset]
            self.check_rows.append(rows.to(dev))
        self.lp_cpu = torch.tensor(lp, dtype=torch.int32)
        self.lp_dev = self.lp_cpu.to(dev)
        if kind == "raw":
            nq = tr.nqp()
            self.tickets = [torch.zeros(cfg.layers * nq, dtype=torch.int64, device=dev) for _ in range(self.n_slots)]
            self.bt = torch.zeros(cfg.layers * nq, dtype=torch.int64, device=dev)
            self._wait = lambda l: tr.wait_layer(self.bt, l)  # noqa: E731
        elif kind == "gin":
            self.tickets = [torch.zeros(cfg.layers * n_ctx, 2, dtype=torch.int64, device=dev) for _ in range(self.n_slots)]
            self.bt = torch.zeros(cfg.layers * n_ctx, 2, dtype=torch.int64, device=dev)
            self._wait = lambda l: tr.wait_layer(self.bt, l, 0, n_ctx)  # noqa: E731
        else:
            self.seqs = [0] * self.n_slots
            self.seq_dev = torch.zeros(1, dtype=torch.int32, device=dev)
            self.flags = tr.flags_ptr()
            self._wait = lambda l: E.wait_flags_seq(self.flags, l, self.seq_dev)  # noqa: E731
        self.p4 = p4
        if p4 == "fused":
            self.ready = torch.zeros(cfg.layers, dtype=torch.int32, device=dev)
            self.side = side_stream()                          # never the capturing stream (kvsource.side_stream)
            if kind == "verbs":
                self.kseq = self.seq_dev                       # the batch's newest request's sequence number
                self._poll = lambda: E.relay_flags(self.flags, cfg.layers, self.seq_dev, self.ready)  # noqa: E731
            else:
                self.kseq = torch.zeros(1, dtype=torch.int32, device=dev)   # incremented by every batch graph
                if kind == "raw":
                    self._poll = lambda: tr.poll(self.bt, cfg.layers, self.kseq, self.ready)  # noqa: E731
                else:
                    self._poll = lambda: tr.poll(self.bt, cfg.layers, 0, n_ctx, self.kseq, self.ready)  # noqa: E731
        elif p4 not in ("5a", "t4s"):
            raise ValueError(f"serving p4 variant {p4}: 5a or fused")
        self.posted = [torch.cuda.Event() for _ in range(self.n_slots)]
        self.fs = fetch_stream or torch.cuda.Stream()      # GDAKI post kernels (P6: a small green context)
        self.check_stream = torch.cuda.Stream()
        self._bad_dev = torch.zeros(8, dtype=torch.int64, device=dev)
        self._bad_host = torch.zeros(8, dtype=torch.int64).pin_memory()
        self._slot = 0
        self.pool = torch.cuda.graph_pool_handle()
        self.buckets = [b for b in (1, 2, 4, 8, 16, 32, 64) if b <= min(max_batch, self.n_slots)]
        self.ex = {B: _FetchExec(self, B) for B in self.buckets}
        # compute time per batch size with the data already in place (graph replayed after its transfer landed)
        self.compute_ms = {}
        for B in self.buckets:
            ex = self.ex[B]
            for _ in range(2):
                self._post_range(0, B)
                ex.launch(0, B - 1)
                torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(3):
                e0.record()
                ex.graph.replay()
                e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            self.compute_ms[B] = float(np.median(ts))
        self.slack = self.compute_ms[1] / 1e3
        nic_ceiling = nic_gbs * 1e9 / self.bytes_per_req
        gpu_ceiling = max(B / (self.compute_ms[B] / 1e3) for B in self.buckets)
        self.ceiling = min(nic_ceiling, gpu_ceiling)
        self.nic_ceiling, self.gpu_ceiling = nic_ceiling, gpu_ceiling

    def _attn(self, l, q, K, V, b, model):
        from .attn_ext import hstu_fwd
        if self.tile:
            mode = 7 | (self.tile_rows << 8) | (self.cfg.layers << 24)
            return hstu_fwd(q, K, V, b.cu_q, b.cu_k, b.max_q, b.max_k, model.cfg.max_len,
                            b.num_targets, model.alpha, kv_ready=self.progress + 8 * l,
                            kv_seq=self.slot_desc.data_ptr(), mode=mode)
        return hstu_fwd(q, K, V, b.cu_q, b.cu_k, b.max_q, b.max_k, model.cfg.max_len, b.num_targets, model.alpha,
                        kv_ready=self.ready.data_ptr() + 4 * l, kv_seq=self.kseq.data_ptr(), mode=1)

    def _post(self, s, split=False):
        if self.kind == "verbs":
            key = id(self.tr)
            seq = VerbsKVSource._engine_seq.get(key, 0) + 1
            VerbsKVSource._engine_seq[key] = seq
            table = self.alternate[s] if self.variant else self.segs_cpu[s]
            if self.tile:
                self.tr.post_reads_tiled(table, self.lp_cpu, seq, self.tile_bytes, int(split), s)
                self.split_pending = split
            else:
                self.tr.post_reads(table, self.lp_cpu, seq)
            self.seqs[s] = seq
            return
        with torch.cuda.stream(self.fs):
            if self.kind == "raw":
                self.tr.post_gets(self.segs_dev[s], self.lp_dev, self.tickets[s])
            else:
                self.tr.post_gets(self.segs_dev[s], self.lp_dev, self.tickets[s], self.peer, ctx0=0, n_ctx=self.n_ctx)
            self.posted[s].record(self.fs)

    def _post_range(self, s0, B):
        for s in range(s0, s0 + B):
            self._post(s)

    def _arm(self, last, s0=None):
        """Point the per-layer waits at slot `last` (the batch's newest request), on the compute stream."""
        main = torch.cuda.current_stream()
        if s0 is None:
            s0 = last
        if self.verify_outputs:
            self.ref_index.fill_(self.variant * self.n_slots + s0)
        if self.tile:
            self.slot_desc.fill_((s0 << 32) | (self.seqs[s0] & 0xffffffff))
        elif self.kind == "verbs":
            self.seq_dev.fill_(self.seqs[last])
        else:
            main.wait_event(self.posted[last])
            self.bt.copy_(self.tickets[last])

    def _check(self, s0, B, after):
        """Sampled data check of the batch's newest request (its data lands last), on a side stream."""
        k = self._slot % self._bad_dev.numel()
        self._slot += 1
        rows = self.check_rows[s0 + B - 1]
        with torch.cuda.stream(self.check_stream):
            self.check_stream.wait_event(after)
            self._bad_dev[k:k + 1].zero_()
            self.E.check_pattern_gpu(self.ring.window, rows, self.seed, self._bad_dev[k:k + 1])
            self._bad_host[k:k + 1].copy_(self._bad_dev[k:k + 1], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.check_stream)
        return ev, k

    def build_references(self):
        """Run an independent, fully landed stock-attention forward for each slot group and payload generation."""
        if not self.verify_outputs:
            raise ValueError("output verification is disabled")
        for variant in (0, 1):
            torch.cuda.synchronize()
            self.variant = variant
            for s in range(self.n_slots):
                table = self.alternate[s] if variant else self.segs_cpu[s]
                self.tr.post_reads(table, self.lp_cpu, 0)
            self.tr.wait_idle()
            bad_words = torch.zeros(1, dtype=torch.int64, device="cuda")
            for s in range(self.n_slots):
                table = self.alternate[s] if variant else self.segs_cpu[s]
                rows = torch.stack((table[:, 1], table[:, 2], torch.zeros_like(table[:, 0]),
                                    table[:, 0] // 8), 1).cuda()
                self.E.check_pattern_gpu(self.ring.window, rows, self.seed, bad_words)
            if bad_words.item():
                raise RuntimeError("reference history failed independent byte-pattern verification")
            for B, ex in self.ex.items():
                compact = Batch([self.L] * B, [self.C] * B)
                for s0 in range(self.n_slots - B + 1):
                    start, end = s0 * self.ring.R, (s0 + B) * self.ring.R
                    def kv(layer):
                        k, v = self.ring.kv(layer)
                        return k[start:end], v[start:end]
                    items = self.slot_items[s0:s0 + B].reshape(-1)
                    x = self.model.embed(items, None, compact.pos_q)
                    y = self.model.forward_cached(x, compact, kv)
                    ex.refs[variant * self.n_slots + s0].copy_(y)
                if not torch.isfinite(ex.refs).all().item():
                    raise RuntimeError("nonfinite reference")
        torch.cuda.synchronize()
        self.variant = 0
        single = self.ex[1].refs
        distinguishable = (single[:self.n_slots] != single[self.n_slots:]).flatten(1).any(dim=1)
        if not distinguishable.all().item():
            raise RuntimeError("at least one slot has identical outputs for both reference histories")
        self.output_errors.zero_()

    def run(self, qps, duration_s, warmup_s=1.0, seed=0, slo_ms=100.0, cotenant=None,
            max_inflight=None, batch_limit=None, fixed_window=False):
        """cotenant: a Cotenant kept busy (two units queued) during the run; its completed units are counted."""
        rng = np.random.default_rng(seed)
        if fixed_window:
            # Conditional Poisson arrivals in each window. Every seed sends the same
            # number of measured requests; a quiet tail counts toward elapsed time.
            warm = np.sort(rng.uniform(0, warmup_s, round(qps * warmup_s)))
            measured = np.sort(rng.uniform(0, duration_s, max(1, round(qps * duration_s))))
            arrivals = np.concatenate([warm, warmup_s + measured])
            n = len(arrivals)
        else:
            n = int(qps * (duration_s + warmup_s))
            arrivals = np.cumsum(rng.exponential(1.0 / qps, size=n))
        limit = self.n_slots if max_inflight is None else max_inflight
        bcap = self.buckets[-1] if batch_limit is None else batch_limit
        if not 1 <= limit <= self.n_slots or bcap < 1:
            raise ValueError("invalid request or batch limit")
        self.output_errors.zero_()
        torch.cuda.synchronize()
        admitted = 0
        peak_active = 0
        cot, cot_done = deque(), 0
        waiting, posted, inflight, finished = deque(), deque(), deque(), deque()
        head, used, nic_free = 0, 0, 0.0
        rec, sizes = [], []
        gpu_ms = 0.0
        n_checks = bad_words = 0
        nb = 0
        i = 0
        c0 = thread_cpu()
        t0 = time.perf_counter()
        while i < n or waiting or posted or inflight or finished:
            now = time.perf_counter() - t0
            if cotenant is not None:
                while cot and cot[0].query():
                    cot.popleft()
                    cot_done += 1
                while len(cot) < 2:
                    cot.append(cotenant.launch())
            while i < n and arrivals[i] <= now:
                waiting.append(arrivals[i])
                i += 1
            while inflight and inflight[0]["done"].query():           # batches finish in order
                b = inflight.popleft()
                t = time.perf_counter() - t0
                b["t"] = t
                if self.check_every and b["k"] % self.check_every == 0:
                    b["chk"] = self._check(b["s0"], b["B"], b["done"])
                finished.append(b)
            while finished and (finished[0].get("chk") is None or finished[0]["chk"][0].query()):
                b = finished.popleft()
                err = 0
                if b.get("chk") is not None:
                    bad = int(self._bad_host[b["chk"][1]])
                    n_checks += 1
                    bad_words += bad
                    err = int(bad > 0)
                rec.extend((a, b["t"] - a, err) for a in b["arr"])
                used -= b["B"]                                         # slots free in ring order
            while waiting and used < limit:                     # post transfers in arrival order
                s = head
                head = (head + 1) % self.n_slots
                used += 1
                a = waiting.popleft()
                self.variant = ((admitted // self.n_slots) % 2) if self.verify_outputs else 0
                split = self.tile and not posted and not inflight and (not waiting or limit == 1)
                self._post(s, split=split)
                admitted += 1
                peak_active = max(peak_active, used)
                t = time.perf_counter() - t0
                nic_free = max(nic_free, t) + self.t_xfer
                posted.append((s, a, nic_free, self.variant))
                if split:
                    break
            while posted and len(inflight) < self.depth:              # form compute batches
                t_start = now if not inflight else max(now, inflight[-1]["fin"])
                if inflight and t_start - now > self.lead:
                    break
                k = 0
                for s, a, land, variant in posted:
                    if land > t_start + self.slack:
                        break
                    k += 1
                if k == 0:
                    if inflight:
                        break
                    k = 1                                              # idle GPU: start now, waits overlap the transfer
                s0 = posted[0][0]
                B = pow2_floor(min(k, self.n_slots - s0, self.buckets[-1], bcap))
                batch = [posted.popleft() for _ in range(B)]
                ex = self.ex[B]
                self.variant = batch[0][3]
                ex.launch(s0, batch[-1][0])
                land_last = batch[-1][2]
                c = self.compute_ms[B] / 1e3
                fin = max(t_start + c, land_last + c / self.cfg.layers)
                inflight.append(dict(done=ex.done, s0=s0, B=B, arr=[request[1] for request in batch], fin=fin, k=nb))
                ex.done = torch.cuda.Event()                           # each batch keeps its own completion event
                nb += 1
                sizes.append(B)
                gpu_ms += self.compute_ms[B]
        wall = time.perf_counter() - t0
        if cotenant is not None:
            torch.cuda.synchronize()
        if len(rec) != n:
            raise RuntimeError("admitted requests did not drain")
        return self._account(rec, sizes, n, c0, wall, warmup_s, slo_ms, gpu_ms,
                             dict(arrival_s=np.asarray([a for a, _, _ in rec if a >= warmup_s]) if fixed_window else None,
                                  batch_hist={int(b): sizes.count(b) for b in set(sizes)} if fixed_window else None,
                                  output_errors=int(self.output_errors.item()), sent=n, completed=len(rec),
                                  peak_active=peak_active, checks=n_checks, bad_words=bad_words, n_slots=self.n_slots,
                                  cotenant_rate=cot_done / wall if cotenant is not None else None),
                             observation_s=duration_s if fixed_window else 0)

    def close(self):
        torch.cuda.synchronize()
        if self.kind == "verbs":
            self.tr.wait_idle()
        for ex in self.ex.values():
            ex.close()
        self.ex = {}
        torch.cuda.synchronize()


class _FetchExec:
    """One CUDA graph for batch size B over the ring; set_slots() re-points it at consecutive slots s0 .. s0+B-1."""

    def __init__(self, srv, B):
        cfg, model, L, C = srv.cfg, srv.model, srv.L, srv.C
        self.srv, self.B, self.R = srv, B, srv.ring.R
        dev = torch.device("cuda")
        b = Batch([L] * B, [C] * B, device=dev)
        self.b = b
        if srv.verify_outputs:
            self.refs = torch.zeros((2 * srv.n_slots, B * C, 8), dtype=cfg.dtype, device=dev)
        self.cu_k0, self.q_dst0 = b.cu_k.clone(), b.q_dst.clone()
        items = torch.randint(0, cfg.n_items, (b.total_q,), device=dev)

        def forward(items):
            if srv.tile:
                x = model.embed(items, None, b.pos_q)
                return model.forward_cached(x, b, srv.ring.kv, attn_fn=srv._attn)
            if srv.p4 == "fused":
                if srv.kind != "verbs":
                    srv.E.seq_inc(srv.kseq)
                srv.side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(srv.side):
                    srv._poll()
                x = model.embed(items, None, b.pos_q)
                y = model.forward_cached(x, b, srv.ring.kv, attn_fn=srv._attn)
                torch.cuda.current_stream().wait_stream(srv.side)
                return y
            x = model.embed(items, None, b.pos_q)
            return model.forward_cached(x, b, srv.ring.kv, before_attn=srv._wait)
        def fwd():
            if srv.verify_outputs:
                batch_items = srv.slot_items.index_select(0, srv.ref_index + offsets).reshape(-1)
            else:
                batch_items = items
            y = forward(batch_items)
            if srv.verify_outputs:
                expected = self.refs.index_select(0, srv.ref_index)[0]
                bad = torch.ne(y, expected).view(B, -1).any(dim=1)
                srv.output_errors.add_(bad.sum())
            return y

        if srv.verify_outputs:
            offsets = torch.arange(B, device=dev, dtype=torch.int64)
        self.items = items
        self._keep = (fwd, items)
        self.done = torch.cuda.Event()
        srv._post_range(0, B)
        srv._arm(B - 1, 0)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            fwd()
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=srv.pool):
            self.out = fwd()                    # the graph's output buffer (valid after each replay)
        torch.cuda.synchronize()

    def set_slots(self, s0):
        torch.add(self.cu_k0, s0 * self.R, out=self.b.cu_k)
        torch.add(self.q_dst0, s0 * self.R, out=self.b.q_dst)

    def launch(self, s0, last):
        self.set_slots(s0)
        self.srv._arm(last, s0)
        self.graph.replay()
        if self.srv.split_pending:
            self.srv.tr.post_rest()
            self.srv.split_pending = False
        self.done.record()

    def close(self):
        self.graph.reset()
        self._keep, self.out = None, None


class Cotenant:
    """A co-located GPU job for P6: back-to-back recompute batches (config cfg, B users of history L) replayed on
    their own stream (optionally a green-context stream that leaves some SMs free)."""

    def __init__(self, model, cfg, L, B, C=256, stream=None):
        srv = type("S", (), {})()
        srv.cfg, srv.model, srv.L, srv.C = cfg, model, L, C
        srv.pool = torch.cuda.graph_pool_handle()
        self.stream = stream or torch.cuda.Stream()
        # capture on the job's own stream: a graph captured in the primary context and replayed on a green-context
        # stream still uses every SM; captured on the green stream, its kernels stay in that partition
        self.ex = _RecomputeExec(srv, B, stream=self.stream)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.stream):
            self.ex.graph.replay()
            e0.record(self.stream)
            self.ex.graph.replay()
            e1.record(self.stream)
        torch.cuda.synchronize()
        self.unit_ms = e0.elapsed_time(e1)

    def launch(self):
        with torch.cuda.stream(self.stream):
            self.ex.graph.replay()
            ev = torch.cuda.Event()
            ev.record(self.stream)
        return ev

    def rate_alone(self, seconds=3.0):
        torch.cuda.synchronize()
        t0, k, q = time.perf_counter(), 0, deque()
        while time.perf_counter() - t0 < seconds:
            while q and q[0].query():
                q.popleft()
                k += 1
            while len(q) < 2:
                q.append(self.launch())
        torch.cuda.synchronize()
        return k / (time.perf_counter() - t0)

    def close(self):
        self.ex.close()


class RecomputeServer(_Common):
    def __init__(self, model, cfg, L, C, max_batch=32, depth=2, slo_ms=100.0, lead_ms=0.5, verify_outputs=False, readout=None, capture_stream=None):
        self.model, self.cfg, self.L, self.C, self.depth, self.lead = model, cfg, L, C, depth, lead_ms / 1e3
        if readout not in (None, 'positions', 'rows', 'queries', 'queries_pos', 'rows_pos', 'scatter_pos') or (readout and not verify_outputs):
            raise ValueError('candidate readout requires verification against the full forward')
        self.dispatcher = None
        self.trace_dispatch = False
        self.readout = readout
        self.verify_outputs = verify_outputs
        if verify_outputs:
            import os
            import socket
            uid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
            self.measurement = dict(gpu_uuid='GPU-'+uid.removeprefix('GPU-'),node=socket.gethostname().split('.')[0],
                                    job=os.environ.get('SLURM_JOB_ID','local'))
            gen = torch.Generator(device='cuda').manual_seed(7853)
            self.full_items = torch.randint(cfg.n_items, (2, L+C), generator=gen, device='cuda')
            self.full_actions = torch.randint(cfg.n_actions, (2, L+C), generator=gen, device='cuda')
            # Candidate IDs have no action feature, as in the fetch workload.
            self.full_actions[:,L:] = cfg.n_actions
            if model.action_emb.size(0) == cfg.n_actions:
                model.action_emb = torch.cat((model.action_emb, torch.zeros_like(model.action_emb[:1])))
            self.output_errors = torch.zeros((), dtype=torch.int64, device='cuda')
        self.pool = torch.cuda.graph_pool_handle()
        self.ex, self.compute_ms = {}, {}
        for B in (1, 2, 4, 8, 16, 32, 64):
            if B > max_batch:
                break
            try:
                ex = _RecomputeExec(self, B, stream=capture_stream)
            except torch.cuda.OutOfMemoryError:
                break
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(3):
                e0.record()
                ex.graph.replay()
                e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            ms = float(np.median(ts))
            if B > 1 and ms > 0.5 * slo_ms:           # a batch this large alone takes half the SLO: stop
                ex.close()
                break
            self.ex[B], self.compute_ms[B] = ex, ms
        self.buckets = sorted(self.ex)
        self.ceiling = max(B / (self.compute_ms[B] / 1e3) for B in self.buckets)
        self.gpu_ceiling, self.nic_ceiling = self.ceiling, float("inf")

    def run(self, qps, duration_s, warmup_s=1.0, seed=0, slo_ms=100.0,
            max_inflight=None, batch_limit=None, fixed_window=False, sender=None):
        # A sender supplies B=1 birth times. The inference queue, batching and completion path stay common.
        if sender is not None and not (fixed_window and self.verify_outputs):
            raise ValueError('custom senders require verified fixed-window measurements')
        rng = np.random.default_rng(seed)
        if sender is not None:
            arrivals = sender.start(warmup_s, duration_s, seed)
            n = len(arrivals)
        elif fixed_window:
            warm = np.sort(rng.uniform(0, warmup_s, round(qps * warmup_s)))
            measured = np.sort(rng.uniform(0, duration_s, max(1, round(qps * duration_s))))
            arrivals = np.concatenate([warm, warmup_s + measured])
            n = len(arrivals)
        else:
            n = int(qps * (duration_s + warmup_s))
            arrivals = np.cumsum(rng.exponential(1.0 / qps, size=n))
        limit = max_inflight if max_inflight is not None else self.depth * self.buckets[-1]
        bcap = self.buckets[-1] if batch_limit is None else batch_limit
        if min(limit,bcap)<1:
            raise ValueError('batch and request limits must be positive')
        dispatch = self.dispatcher
        completed_lanes = [] if dispatch else None
        if dispatch:
            dispatch.reset()
        if self.verify_outputs:
            self.output_errors.zero_()
        torch.cuda.synchronize()
        queue, inflight = deque(), deque()
        rec, sizes = [], []
        gpu_ms = 0.0
        i = active = peak = launched = 0
        c0 = thread_cpu()
        epoch = time.time_ns()
        t0 = time.perf_counter()
        poll_sender = getattr(sender, 'poll', None)
        scheduled_count = n
        while i < scheduled_count or queue or inflight:
            now = time.perf_counter() - t0
            while i < scheduled_count and arrivals[i] <= now:
                queue.append(arrivals[i])
                i += 1
            if poll_sender is not None:
                extra = poll_sender(now)
                queue.extend(extra)
                n += len(extra)
            if dispatch:
                dispatch.promote_ready(inflight)
            while inflight and inflight[0]["done"].query():
                batch = inflight.popleft()
                t = time.perf_counter() - t0
                rec.extend((a, t - a, 0) for a in batch["arr"])
                active -= len(batch["arr"])
                if sender is not None:
                    added = sender.replacements(t, len(batch["arr"]))
                    queue.extend(added)
                    n += len(added)
                if dispatch:
                    completed_lanes.extend([batch["lane"]]*len(batch["arr"]))
            while queue and active < limit and len(inflight) < self.depth:
                t_start = now if dispatch or not inflight else max(now, inflight[-1]["fin"])
                if inflight and t_start - now > self.lead:
                    break
                B = pow2_floor(min(len(queue), self.buckets[-1], bcap, limit-active))
                lane = dispatch.available(inflight) if dispatch else 0
                if lane is None:
                    break
                if lane:
                    B = min(B,dispatch.secondary_cap)
                arr = [queue.popleft() for _ in range(B)]
                if dispatch:
                    ev = dispatch.submit(lane,B,launched%2)
                else:
                    ex = self.ex[B]
                    if self.verify_outputs:
                        ex.first.fill_(launched % 2)
                    ex.graph.replay()
                    ev = torch.cuda.Event()
                    ev.record()
                inflight.append(dict(done=ev, arr=arr, fin=t_start + self.compute_ms[B] / 1e3,lane=lane))
                sizes.append(B)
                active += B
                peak = max(peak, active)
                launched += B
                gpu_ms += self.compute_ms[B]
        wall = time.perf_counter() - t0
        if not fixed_window:
            return self._account(rec, sizes, n, c0, wall, warmup_s, slo_ms, gpu_ms, dict(checks=0,bad_words=0))
        if not self.verify_outputs or len(rec)!=n:
            raise RuntimeError('verified fixed-window serving must check and drain every request')
        measured_end = max(warmup_s+duration_s,rec[-1][0]+rec[-1][1])
        # Keep the quiet tail physically idle until this denominator/window ends.
        # Otherwise the next trial could contaminate its NVML utilization samples.
        remaining = measured_end - (time.perf_counter() - t0)
        if remaining > 0:
            time.sleep(remaining)
        trace = {}
        if self.trace_dispatch:
            records = np.asarray(rec)
            order = np.argsort(records[:,0],kind='stable')
            arrivals = records[order,0]
            end = np.minimum(measured_end,(records[:,0]+records[:,1])[order])
            end = np.maximum.accumulate(np.maximum(end,warmup_s))
            left = np.maximum(arrivals,np.r_[warmup_s,end[:-1]])
            trace['live_request_seconds'] = float(np.maximum(0.,end-left).sum())
            lanes = np.asarray(completed_lanes,dtype='u1') if dispatch else np.zeros(n,dtype='u1')
            warm = records[:,0]<warmup_s
            trace['request_stream'] = lanes[~warm]
            trace['warm_arrival_s'] = records[warm,0]
            trace['warm_latency_ms'] = records[warm,1]*1000
            trace['warm_stream_id'] = lanes[warm]
        return self._account(rec, sizes, n, c0, wall, warmup_s, slo_ms, gpu_ms,
                             dict(**self.measurement, **trace, arrival_s=np.asarray([a for a,_,_ in rec if a>=warmup_s]),
                                  batch_hist={int(b):sizes.count(b) for b in set(sizes)}, peak_active=peak,
                                  output_errors=int(self.output_errors.item()) + (sum(int(s.output_errors.item()) for s in dispatch.servers[1:]) if dispatch else 0), sent=n,completed=len(rec),
                                  window_begin_us=round(epoch/1000+warmup_s*1e6),
                                  window_end_us=round(epoch/1000+measured_end*1e6),
                                  clock_offset_change_us=round((time.time_ns()-epoch)/1000-(time.perf_counter()-t0)*1e6)),
                             observation_s=duration_s)

    def close(self):
        torch.cuda.synchronize()
        for ex in self.ex.values():
            ex.close()
        self.ex = {}
        torch.cuda.synchronize()


class _RecomputeExec:
    def __init__(self, srv, B, stream=None):
        cfg, model, L, C = srv.cfg, srv.model, srv.L, srv.C
        dev = torch.device("cuda")
        b = Batch([0] * B, [C] * B, new=[L] * B, device=dev)
        if getattr(srv, 'verify_outputs', False):
            # Request IDs alternate two fixed token histories regardless of the chosen batch.
            self.first = torch.zeros(1, dtype=torch.long, device=dev)
            offsets = torch.arange(B, device=dev)
            readout = None
            prepared = None
            if srv.readout:
                from .recompute_readout import CandidateReadout, PreparedPositions
                if srv.readout.endswith('_pos') or srv.readout == 'positions':
                    prepared = PreparedPositions(model,b)
                if srv.readout != 'positions':
                    readout = CandidateReadout(model,b,srv.readout.removesuffix('_pos'))
            def full(optimized=False):
                row = (offsets + self.first) % 2
                items = srv.full_items.index_select(0,row).flatten()
                acts = srv.full_actions.index_select(0,row).flatten()
                x = prepared(items,acts) if optimized and prepared else model.embed(items,acts,b.pos_full)
                return readout(x) if optimized and readout else model.forward_full(x,b)
            refs = []
            for start in (0,1):
                self.first.fill_(start)
                refs.append(full().detach().clone())
            refs = torch.stack(refs)
            if not torch.isfinite(refs).all().item() or torch.equal(refs[0],refs[1]):
                raise RuntimeError('full-forward output references must be finite and distinguishable')
            self.first.zero_()
            def fwd():
                y = full(optimized=True)
                ref = refs.index_select(0,self.first).view_as(y)
                srv.output_errors.add_((y != ref).reshape(B,-1).any(dim=1).sum())
            self._keep = (fwd, b, refs, offsets)
        else:
            items = torch.randint(0, cfg.n_items, (b.total_k,), device=dev)
            acts = torch.randint(0, cfg.n_actions, (b.total_k,), device=dev)
            def fwd():
                return model.forward_full(model.embed(items, acts, b.pos_full), b)
            self._keep = (fwd, items, acts, b)
        st = stream or torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            fwd()
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        if stream is not None:
            with torch.cuda.graph(self.graph, pool=srv.pool, stream=stream):
                fwd()
        else:
            with torch.cuda.graph(self.graph, pool=srv.pool):
                fwd()
        torch.cuda.synchronize()
        with torch.cuda.stream(st):
            self.graph.replay()                 # first launch now, GPU otherwise idle
        torch.cuda.synchronize()

    def close(self):
        self.graph.reset()
        self._keep = None
