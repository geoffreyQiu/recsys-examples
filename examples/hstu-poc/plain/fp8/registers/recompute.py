"""Measure isolated host-clock full recompute at the register quotas used by FP8 fetch."""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import torch
import grid

from registers import parse_route,load_bf16,quotas
from shapes import MODELS,BATCHES,HISTORIES


def cost_table():
    archive=Path(__file__).resolve().parents[1]/'timing-oracles.csv'
    result=defaultdict(dict)
    with archive.open() as f:
        for r in csv.DictReader(f):
            if r['mode']=='recompute':
                result[r['model'],int(r['B'])][int(r['H'])]=float(r['host_mean_ms'])
    return result


def duration(timings, shape):
    m,b,h=shape
    times=timings[m,b]
    nearest=min(times,key=lambda i:abs(math.log(i/h)))
    return times[nearest]


def manifest(path):
    rows={}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r.get('mode','verbs.t4s.tile')!='verbs.t4s.tile':continue
            k=r['model'],int(r['B']),int(r['H'])
            if k in rows:raise ValueError(f'Duplicate route {k}')
            rows[k]=r.get('route') or r.get('variant')
            if not rows[k] or rows[k] in ('installed','previous'):
                raise ValueError(f'Final control needs the concrete FP8 producer at {k}, received {rows[k]}')
    expected={(m,b,h) for m in MODELS for b in BATCHES for h in HISTORIES}
    if set(rows)!=expected:
        raise ValueError(f'Unexpected frozen shapes: {set(rows)-expected}, missing {expected-set(rows)}')
    return rows


@lru_cache(None)
def previous_route(model,b,h):
    import onchip
    return onchip.select(model,b,h,wait_mode=4)


def arms_for(route,shape):
    native=(24,240)
    base,p,c=parse_route(route)
    prior=previous_route(*shape)
    prior_pair=parse_route(prior)[1:]
    return list(dict.fromkeys(['stock',native,prior_pair,quotas(base,24),(p,c)]))


def arm_name(arm):
    return arm if isinstance(arm,str) else '/'.join(map(str,arm))


@lru_cache(None)
def binary(arm):
    mod=load_bf16(*arm)
    op=mod.build(128)
    op.set_wire(0,0,0,0,0,0)
    op.set_kv_wait(0,0,0,False,0)
    return op,hashlib.sha256(mod.binary_path(128).read_bytes()).hexdigest()


class MeasuredModel:
    def __init__(self,model):
        torch.manual_seed(19231)
        self.model=grid.HSTU(grid.CONFIGS[model])
        self.stock=self.model.attention
        head=self.model.head
        def save_head(x):
            self.model.probe_output=head(x)
            return self.model.probe_output
        self.model.head=save_head

    def run(self,b,h,arm,n):
        cfg=self.model.cfg
        calls=[]
        if arm=='stock':
            sha=None
            self.model.attention=self.stock
        else:
            op,sha=binary(arm)
            def attention(q,k,v,cuq,cuk,mq,mk,targets,layer=None):
                if torch.cuda.is_current_stream_capturing():
                    calls.append(layer)
                return op.hstu_varlen_fwd_90(q,k,v,cuq,cuk,None,None,mq,mk,cfg.max_len,None,targets,
                                             1,-1,0,self.model.alpha,None,None,-1,0)[0]
            self.model.attention=attention
        torch.manual_seed(100000*b+h)
        args=SimpleNamespace(isolated=True,eager=False,clock='host',sync=False,ext=False,
                             min_iters=n,max_iters=n,budget_s=.08)
        r=grid.run_cell(self.model,cfg,'recompute',[h]*b,[1024]*b,args,{})
        if arm!='stock' and calls!=list(range(cfg.layers)):
            raise ValueError(f'Expected calibrated BF16 kernel in all layers, got {calls}')
        if len(r['host_samples_ms'])!=n or r['score_count']!=b*1024*8:
            raise ValueError('Incomplete host timings or candidate scores')
        self.model.probe_output=None
        return dict(arm=arm_name(arm),binary_sha256=sha,host_ms=r['host_samples_ms'],score_sha256=r['score_sha256'],
                    score_count=r['score_count'],gpu_mean_ms=r['mean_ms'],captured_layers=calls)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parents[1]/'selected.csv')
    ap.add_argument('--model',choices=tuple('SML'));ap.add_argument('--batch',type=int);ap.add_argument('--history',type=int)
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--nshards',type=int,default=1)
    ap.add_argument('--blocks',type=int,default=3)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    policy_hash=hashlib.sha256(a.manifest.read_bytes()).hexdigest() if a.manifest else None
    routes=manifest(a.manifest)
    routes={k:v for k,v in routes.items() if all(q is None or q==item for q,item in zip((a.model,a.batch,a.history),k))}
    if not routes:raise ValueError('No measured shape matches the requested filters')
    timings=cost_table()
    # Greedy assignment avoids four long L/B32 requests accumulating on one GPU.
    shards=[[] for _ in range(a.nshards)];load=[0.0]*a.nshards
    shapes=sorted(routes,key=lambda s:-duration(timings,s)*len(arms_for(routes[s],s)))
    for s in shapes:
        target=load.index(min(load));shards[target].append(s)
        load[target]+=(duration(timings,s)*12+100)*len(arms_for(routes[s],s))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    completed=set()
    if a.out.is_file():
        for line in a.out.read_text().splitlines():
            r=json.loads(line)
            if r['manifest_sha256']!=policy_hash or r['phase']!='final':raise ValueError('Incompatible resumed measurements')
            completed.add((r['model'],r['B'],r['H'],r['block']))
    # Construct one model at a time; large model weights share no graph with the next model.
    gpu=str(torch.cuda.get_device_properties(0).uuid)
    with a.out.open('a',buffering=1) as out:
        for m in ('M','L','S'):
            measured=MeasuredModel(m)
            for shape in (s for s in shards[a.shard] if s[0]==m):
                _,b,h=shape
                previous=duration(timings,shape)
                n=max(6,min(48,math.ceil(90/previous)))
                route=routes[shape]
                base_order=arms_for(route,shape)
                rng=random.Random(9715+b+h)
                rng.shuffle(base_order)
                score=None
                for block in range(a.blocks):
                    if (*shape,block) in completed:continue
                    order=base_order[block%len(base_order):]+base_order[:block%len(base_order)]
                    records=[]
                    for arm in order:
                        rec=measured.run(b,h,arm,n)
                        if score is not None and rec['score_sha256']!=score:
                            raise ValueError(f'Unmatched recompute scores at {m} {b} {h} {arm}')
                        score=rec['score_sha256'];records.append(rec)
                    row=dict(workflow='recompute',phase='final',design='full',model=m,B=b,H=h,C=1024,route=route,
                        previous_route=previous_route(m,b,h),manifest_sha256=policy_hash,job=os.environ['SLURM_JOB_ID'],gpu=gpu,block=block,
                        seed=100000*b+h,results=records)
                    print(json.dumps(row,separators=(',',':')),file=out,flush=True)
                print(m,b,h,route,flush=True)
                gc.collect();torch.cuda.empty_cache()
            del measured
            gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
