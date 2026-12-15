"""Request SoL for native BF16 HSTU with packed FP8 history in the producer."""
import math
import os
from functools import lru_cache
import sol as base

HW, LAT, CFG = base.HW, base.LAT, base.CFG
GROUP = int(os.environ.get("FP8_GROUP", "1"))


def geometry(model):
    """get_tile_size_fwd<Headdim, false, false> in Hopper utils.h."""
    return 128, 128 if CFG[model][3] == 128 else 64, 12, 1


def kv_bytes(model, b, h, group=GROUP):
    layers, _, heads, d = CFG[model]
    if group not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError(f"Invalid FP8 scale group {group}")
    return layers * 2 * b * math.ceil(h / 64) * heads * (64*d + 4*(64//group))


@lru_cache(maxsize=2048)
def attention_pairs(model, h, c, cached):
    """Scheduled QK and PV rectangle sizes per user, shared with the BF16 Hopper kernel.

    As in hstu_fwd_kernel.h, is_jump compares the local Q-block index to history.
    The input grid aligns H to blockN, so history and candidate tile work are separable.
    """
    bm, bn, _, _ = geometry(model)
    q_len, k_len = (c if cached else h+c), h+c
    history_blocks = math.ceil(h/bn)
    history_pairs = candidate_pairs = 0
    for q in range(0, q_len, bm):
        offset = k_len - q_len
        upper = math.ceil(min(k_len, q+bm+offset)/bn)
        mask_steps = upper - (q+offset)//bn
        visited = upper
        if q > h:
            visited = mask_steps + min(upper-mask_steps, history_blocks)
        h_visited = min(visited, history_blocks)
        history_pairs += h_visited * bm * bn
        candidate_pairs += (visited-h_visited) * bm * bn
    return history_pairs, candidate_pairs


def native_attention(original, *, scheduled_pairs, heads, d, hbm, extra_fp32=0):
    """Use nominal HSTU work on the rate axis and issued tile work in operator time."""
    effective = base.op(original["name"], 4*heads*d*scheduled_pairs, hbm,
                        heads*scheduled_pairs, 4*heads*scheduled_pairs + extra_fp32,
                        original["layer"], original["part"])
    effective["scheduled_tensor_flops"] = effective["flops"]
    effective["flops"] = original["flops"]
    return effective


def gather_candidates(b, c, hidden):
    # x[cand_in_full] and x[cand_in_q] materialize selected BF16 rows before the head.
    return base.op("gather head inputs", hbm=b*c*(4*hidden+8), part="gather")


def ops_fetch(m, b, h, C=1024):
    layers, hidden, heads, d = CFG[m]
    bm, _, _, _ = geometry(m)
    h_pairs, c_pairs = attention_pairs(m, h, C, True)
    out_bytes = 2*b*C*heads*d
    ops = []
    for o in base.ops_fetch(m, b, h, C):
        part, layer = o["part"], o["layer"]
        if part == "ac":
            # Native candidate tiles run first, accumulating in registers through the history sweep.
            o = native_attention(o, scheduled_pairs=b*c_pairs, heads=heads, d=d, hbm=o["hbm"]-out_bytes)
        elif part == "ah":
            elements = 2*b*h*heads*d*math.ceil(C/bm)
            o = native_attention(o, scheduled_pairs=b*h_pairs, heads=heads, d=d,
                                 hbm=kv_bytes(m,b,h)//layers, extra_fp32=elements)
        ops.append(o)
        if part == "g1":
            # One BF16 source read, one destination write, one int64 index per row per index_copy_.
            for tensor in ("K", "V"):
                ops.append(base.op("scatter candidate "+tensor, hbm=2*out_bytes+8*b*C, layer=layer, part="scatter"))
        if part == "ah":
            ops.append(base.op("attention output", hbm=out_bytes, layer=layer, part="output"))
    ops.insert(-1, gather_candidates(b,C,hidden))
    return ops


def ops_recompute(m, b, h, C=1024):
    _, hidden, heads, d = CFG[m]
    history, candidates = attention_pairs(m,h,C,False)
    ops = []
    for o in base.ops_recompute(m,b,h,C):
        if o["part"] == "ac":
            o = native_attention(o, scheduled_pairs=b*(history+candidates), heads=heads, d=d, hbm=o["hbm"])
        ops.append(o)
    ops.insert(-1, gather_candidates(b,C,hidden))
    return ops


def sol_recompute(m, b, h, C=1024):
    return LAT["t_in"] + sum(o["t"] for o in ops_recompute(m,b,h,C)) + LAT["t_out"]


def sol_fetch(c, B, L, C=256, rows=None, per_layer=False, t_rdma=None, *, payload_bw=None,
              attention_tile_rows=None, share_ingress_hbm=False, movement_only=False):
    """Fetch SoL: the NIC streams layer after layer (each layer's history from its end, `rows` rows per step; None =
    continuous); the compute chain waits for the tiles it consumes. per_layer: a layer's attention waits for the
    whole layer. payload_bw overrides the effective NIC-to-GPU payload rate in bytes/s for sensitivity studies.
    attention_tile_rows models the consumer's key tile separately from the publication group.
    share_ingress_hbm reserves bandwidth for NIC writes while the payload is landing.
    movement_only retains HBM service and tile dependencies, with zero arithmetic and fixed startup/notification time.
    Returns (latency, dict of parts)."""
    n, h, H, d = CFG[c]
    t_rdma = LAT["t_rdma"] if t_rdma is None else t_rdma
    bandwidth = HW["nic"] if payload_bw is None else payload_bw
    ops = ops_fetch(c, B, L, C)
    t_in, t_out = LAT["t_in"], LAT["t_out"]
    if movement_only:
        t_in = t_out = t_rdma = 0.0
        for o in ops:
            o["t"] = o["hbm"] / HW["hbm"]
    layer_bytes = kv_bytes(c,B,L) / n
    rows = rows or max(1, L // 256)            # "continuous": 256 steps per layer
    tile = attention_tile_rows or rows
    t_first = t_rdma
    xfer = t_rdma + n * layer_bytes / bandwidth

    if share_ingress_hbm and not 0 < bandwidth < HW["hbm"]:
        raise ValueError("The ingress rate must be positive and below the shared HBM bandwidth")

    def duration(start, operation, count=1, total=1):
        gpu = operation["t"] * count / total
        if not share_ingress_hbm:
            return gpu
        # An operator can move data throughout its compute window. Integrate available
        # HBM service before, during and after the stream of incoming NIC writes.
        hbm = HW["hbm"]
        demand = operation["hbm"] * count / total
        before = min(demand, max(0, t_first-start) * hbm)
        during = min(max(0, xfer-max(start, t_first)), (demand-before)/(hbm-bandwidth))
        memory_time = (demand + during*bandwidth) / hbm
        return max(gpu, memory_time)

    t = t_in + duration(t_in, ops[0])
    for o in ops[1:-1]:
        l = o["layer"]
        if o["part"] != "ah":
            t += duration(t, o)
            continue
        land0 = t_first + l * layer_bytes / bandwidth
        if per_layer:
            t = max(t, land0 + layer_bytes / bandwidth)
            t += duration(t, o)
            continue
        for k in range(math.ceil(L/tile)):
            start = k*tile
            end = min(start + tile, L)
            published = min(L, math.ceil(end/rows) * rows)
            land = land0 + published / L * layer_bytes / bandwidth
            t = max(t, land)
            t += duration(t, o, end-start, L)
    t += duration(t, ops[-1]) + t_out
    comp = t_in + sum(o["t"] for o in ops) + t_out
    return t, dict(transfer=xfer, compute=comp, after_last=t - xfer)
