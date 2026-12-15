"""Check every selected FP8 route with delayed tile arrival and poisoned GPU buffers."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path

import torch
from hstu_poc.model import CONFIGS,HSTU
from readiness import check
import fused
from followup_dispatch import implementation as load_fetch

def binary_sha(module):
    if hasattr(module, 'binary_path'):
        path = Path(module.binary_path(128))
    else:
        path, = (Path(module.__file__).resolve().parent/'objects/128').glob('*.so')
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--shard',type=int,required=True);p.add_argument('--nshards',type=int,default=8)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    routes=defaultdict(list)
    with a.manifest.open() as f:
        for r in csv.DictReader(f):
            if r.get('mode','verbs.t4s.tile')=='verbs.t4s.tile':
                routes[r['model'],r.get('route') or r['variant']].append((int(r['B']),int(r['H'])))
    sha=hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as out:
        for (m,name),cells in sorted(routes.items())[a.shard::a.nshards]:
            # Check at least one non-multiple for boundary rules when one exists.
            prefer=[]
            for b,h in cells:
                quality=0
                if 'bd-' in name:
                    import boundary
                    from registers import parse_route
                    base=parse_route(name)[0]
                    geom,rows,rule=boundary.parse(base)
                    if h>=rows and h%rows:quality=1
                prefer.append((-quality,b*abs(h-2048),b,h))
            _,_,b,h=min(prefer)
            hstu=HSTU(CONFIGS[m]);mod=load_fetch(name);mod.build(128)
            old=fused.matched_attention;fused.matched_attention=mod.matched_attention
            try:
                record=check(hstu,b,h,1024,1)
            finally:
                fused.matched_attention=old
            if record['impl']['bit_different']!=0:raise ValueError(f'Output mismatch {m} {b} {h} {name}')
            row=dict(**record,route=name,manifest_sha256=sha,binary_sha256=binary_sha(mod),
                     gpu=str(torch.cuda.get_device_properties(0).uuid),job=os.environ['SLURM_JOB_ID'])
            print(json.dumps(row,separators=(',',':')),file=out,flush=True)
            print(f'Gate passed {m} {b} {h} {name}',flush=True)


if __name__=='__main__':main()
