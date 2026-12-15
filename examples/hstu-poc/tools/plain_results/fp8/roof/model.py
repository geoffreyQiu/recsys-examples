"""Per-request speed roofline for fused FP8 host-cache fetch and BF16 full recompute."""
import math
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(PROJECT / 'tools'), str(PROJECT / 'plain' / 'fp8')]

import boundary
import fp8_sol as sol
from policy import publication_rows
from registers import parse_route

if sol.GROUP != 1 or publication_rows(8, 1, 1024) != 128:
    raise ValueError("The follow-up benchmark requires FP8 group 1 and minimum publication width 128")

C = 1024
GROUP = 1
DENSE_HISTORIES = range(512, 32769, 128)
PRIVATE = {'direct', 'bulkdual', 'asyncstage', 'mathkv', 'mathk', 'mathv', 'mathvec',
           'packedg1', 'packed8', 'packed4', 'local-w2', 'local-w3', 'local-w4'}


@dataclass(frozen=True)
class Sharing:
    # Bits are chronological from the oldest token. The physical queue runs tail-first.
    share: tuple
    owners: int
    queues: int

    @property
    def shared_count(self):
        return sum(self.share)


def tile_policy(route, h, rows):
    """Return the queue geometry and the actual shared predicate in chronological order."""
    name, _, _ = parse_route(route)
    if h % rows:
        raise ValueError(f'Expected native-aligned history, got H{h} with {rows}-row tiles')
    tiles = h // rows
    if name.startswith('bd-'):
        geom, _, _ = boundary.parse(name)
        plan = boundary.plan(name, h, rows)
        return geom, tuple(map(plan.shared, range(tiles)))
    fixed = re.fullmatch(r'c8-s([0-8])-ppushq(fit)?', name)
    if fixed:
        eighths = int(fixed[1])
        geom = 'fit' if fixed[2] else 'grid'
        return geom, tuple((i * 5) % 8 < eighths for i in range(tiles))
    if name in PRIVATE or re.fullmatch(r'local-(r|sw)\d+', name):
        return 'private',(False,) * tiles
    raise ValueError(f'Unmodeled FP8 producer {route}')


def membership(route, history, rows):
    return tile_policy(route,history,rows)[1]


def sharing(model, b, h, route):
    _, rows, _, _ = sol.geometry(model)
    _, _, heads, _ = sol.CFG[model]
    owners = b * heads * (C // 128)
    geom, flags = tile_policy(route,h,rows)
    if geom in ('fit','fitm','fix'):
        if owners != 32:
            raise ValueError(f'Fitted layout requires 32 output owners: {model} B{b} H{h}')
        queues = 15
    elif geom == 'private':
        queues = 0
    else:
        queues = owners // 4
    return Sharing(flags, owners, queues)


def hbm_seconds(start, demand, first, last):
    """HBM service time for the GPU while a concurrent NIC writer claims its line rate."""
    hbm, nic = sol.HW['hbm'], sol.HW['nic']
    before = min(demand, max(0., first - start) * hbm)
    during = min(max(0., last - max(start, first)), (demand - before) / (hbm - nic))
    return (demand + during * nic) / hbm


def arithmetic_time(op):
    return max(op.get('scheduled_tensor_flops', op['flops']) / sol.HW['tensor'],
               op['sfu'] / sol.HW['sfu'], op['fp32'] / sol.HW['fp32'])


def request(model, b, h, route):
    """Operator/to-tile dependencies with eager helper decode and independent NIC ingress."""
    layers, _, heads, dim = sol.CFG[model]
    _, tile, _, _ = sol.geometry(model)
    sched = sharing(model, b, h, route)
    nt = len(sched.share)
    pub = publication_rows(layers, b, h)
    payload = sol.kv_bytes(model, b, h, GROUP)
    layer_payload = payload // layers
    tile_payload = layer_payload // nt
    dto = 2 * tile * dim                   # elements in both K and V for one head
    private_decode = dto * sched.owners
    helper_decode = dto * sched.queues
    common = dict(pub_rows=pub, shared_tiles=sched.shared_count, history_tiles=nt,
                  shared_owner_uses=2*layers*sched.shared_count*sched.owners,
                  owner_decode_elements=layers*(nt-sched.shared_count)*private_decode,
                  helper_decode_elements=layers*sched.shared_count*helper_decode,
                  DSM_BF16_payload_bytes=layers*sched.shared_count*private_decode*2)
    ops = sol.ops_fetch(model, b, h, C)
    # When there is no helper work this is exactly the previously validated native model.
    if not sched.shared_count:
        t, _ = sol.sol_fetch(model, b, h, C, rows=pub, attention_tile_rows=tile, share_ingress_hbm=True)
        return ops, t, common
    first = sol.LAT['t_rdma']
    last = first + payload / sol.HW['nic']
    def after(t, arithmetic, memory):
        return t + max(arithmetic, hbm_seconds(t, memory, first, last))

    # For a given shape the per-tile work is constant. Arrival[k] follows the
    # reverse-RDMA byte ranges and accounts for a partially filled final group.
    arrivals = [min(h, math.ceil((k+1)*tile/pub)*pub)/h*layer_payload/sol.HW['nic']
                for k in range(nt)]
    t = sol.LAT['t_in']
    for op in ops:
        if op['part'] == 'ac':
            candidate = op
            layer_start = t
        elif op['part'] == 'ah':
            owner = after(layer_start, arithmetic_time(candidate), candidate['hbm'])
            helper = layer_start
            offset = first + op['layer'] * layer_payload / sol.HW['nic']
            native_math = (op['fp32'] - nt*private_decode)/nt
            mma = op['scheduled_tensor_flops']/nt/sol.HW['tensor']
            sfu = op['sfu']/nt/sol.HW['sfu']
            private_stage = max(mma,sfu,(native_math+private_decode)/sol.HW['fp32'])
            shared_stage = max(mma,sfu,native_math/sol.HW['fp32'])
            # Each shared tile gets one packed read (ideal cache reuse) and one
            # decode per cluster. DSM handoff is a precedence edge of zero duration.
            for shared, arrival in zip(reversed(sched.share), arrivals):
                available = offset + arrival
                if shared:
                    helper = after(max(helper, available),helper_decode/sol.HW['fp32'],tile_payload)
                    owner = max(owner, helper) + shared_stage
                else:
                    owner = after(max(owner, available), private_stage, tile_payload)
            # The two optimistic schedules cannot concurrently exceed any shared
            # device-wide peak on the candidate and history phases combined.
            tensor = candidate['scheduled_tensor_flops'] + op['scheduled_tensor_flops']
            conversions = (nt-sched.shared_count)*private_decode + sched.shared_count*helper_decode
            fp32 = candidate['fp32'] + nt*native_math + conversions
            work = max(tensor/sol.HW['tensor'], fp32/sol.HW['fp32'],
                       (candidate['sfu'] + op['sfu'])/sol.HW['sfu'])
            both = after(layer_start, work, candidate['hbm'] + layer_payload)
            t = max(owner, helper, both)
        else:
            t = after(t, arithmetic_time(op), op['hbm'])
    return ops, t + sol.LAT['t_out'], common


@lru_cache(maxsize=10000)
def model_row(model, b, h, workflow, route):
    if workflow == 'fetch':
        ops, seconds, details = request(model,b,h,route)
        deposit = sol.kv_bytes(model,b,h,GROUP)
    else:
        ops = sol.ops_recompute(model,b,h,C)
        seconds = sol.sol_recompute(model,b,h,C)
        deposit = 0
        details = dict.fromkeys(('pub_rows','shared_tiles','history_tiles','shared_owner_uses',
                                 'owner_decode_elements','helper_decode_elements','DSM_BF16_payload_bytes'),0)
    flops = int(sum(op['flops'] for op in ops))
    hbm = int(sum(op['hbm'] for op in ops) + deposit)
    return dict(model=model, B=b, H=h, C=C, workflow=workflow, producer=route,
                useful_tensor_FLOPs=flops, modeled_HBM_bytes=hbm, wire_payload_bytes=deposit,
                scheduled_tensor_FLOPs=int(sum(op.get('scheduled_tensor_flops',op['flops']) for op in ops)),
                arithmetic_intensity=flops/hbm, sol_ms=1000*seconds,
                sol_TFLOPs=flops/seconds/1.e12, **details)
