"""Isolated host-wall requests over the actual IB link; one native capture per arm/shape/block."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean
import sys

import torch
import banks, fused, grid, p2
import followup_dispatch as policy
from codec import block_bytes
from shapes import BASIC, TILE, RAW, WAIT
from transport import FpRaw,FpVerbs,fill_host,bank_hash

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def digest(values):
    return hashlib.sha256(values.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

def binary(mod):
    mod.build(128)
    if hasattr(mod,'binary_path'):
        return Path(mod.binary_path(128))
    return next((Path(mod.__file__).parent/'objects/128').glob('*.so'))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model', choices=tuple('SML'));ap.add_argument('output',type=Path)
    ap.add_argument('--manifest',type=Path,default=Path(__file__).with_name('selected.csv'))
    ap.add_argument('--batch',type=int);ap.add_argument('--history',type=int)
    ap.add_argument('--rounds',type=int,default=3);ap.add_argument('--mode',default=TILE,choices=WAIT)
    ap.add_argument('--min-iters',type=int,default=12);ap.add_argument('--max-iters',type=int,default=48)
    a=ap.parse_args()
    cases={}
    with a.manifest.open() as src:
        for r in csv.DictReader(src):
            if r['model']!=a.model or r.get('mode',a.mode)!=a.mode:continue
            b,h=int(r['B']),int(r['H'])
            if a.batch is not None and a.batch!=b or a.history is not None and a.history!=h:continue
            r.setdefault('arm','installed')
            arms=cases.setdefault((b,h),[])
            if r['arm'] in arms:raise ValueError(r)
            arms.append(r['arm'])
    if not cases:raise ValueError('No measured shape matches the requested model, batch and history')
    cfg=grid.CONFIGS[a.model]
    reference={}
    with Path(__file__).with_name('timing-oracles.csv').open() as stream:
        for r in csv.DictReader(stream):
            if (r['model'],r['mode'])==(a.model,a.mode):
                reference[int(r['B']),int(r['H'])]=r
    a.output.parent.mkdir(parents=True,exist_ok=True)
    cell=grid.run_cell
    from hstu_poc.ext import ext
    ext()
    p2.VerbsKVSource,p2.RawGdakiSource=FpVerbs,FpRaw
    p2.fill_pool=lambda E,buf,seed:fill_host(buf,cfg.heads,cfg.head_dim,1)
    @torch.inference_mode()
    def run(args,rank,world,extra,gpus=None):
        if world!=1 or rank!=0 or torch.cuda.get_device_properties(0).multi_processor_count!=132:
            raise ValueError('Expected one H100 SXM inference GPU')
        torch.manual_seed(19231)
        model=grid.HSTU(cfg)
        head,embed=model.head,model.embed
        def scores(x):
            model.probe_output=head(x)
            return model.probe_output
        def embed_input(items,actions,pos):
            model.last_items=items
            return embed(items,actions,pos)
        model.head=scores;model.embed=embed_input
        hashes={}; score_map={}
        policy_file=os.environ.get('FOLLOWUP_POLICY')
        policy_hash=sha(Path(policy_file)) if policy_file else ''
        manifest_hash=sha(a.manifest)
        with a.output.open('x') as stream:
            for rep in range(a.rounds):
                ordered=list(cases) if rep%2==0 else list(reversed(cases))
                for b,h in ordered:
                    arms=cases[b,h]
                    for arm in arms[rep%len(arms):]+arms[:rep%len(arms)]:
                        from registers import parse_route
                        if arm=='previous':route=policy.previous(a.model,b,h,a.mode)
                        elif arm in ('installed','native-control'):
                            route=policy.selected(a.model,b,h,a.mode)
                            if arm=='native-control':route=parse_route(route)[0]
                        else:route=arm
                        mod=policy.implementation(route)
                        if route not in hashes:hashes[route]=sha(binary(mod))
                        if arm=='installed':
                            policy.install([(a.model,b,h,a.mode)])
                            installed_attention=fused.matched_attention
                            if installed_attention is not policy.matched_attention:
                                raise ValueError('Follow-up did not install on the normal FP8 attention entry point')
                        history_count={}
                        def dispatch(*values,**opts):
                            word=opts.get('wait_mode',0)
                            if torch.cuda.is_current_stream_capturing():
                                history_count[word]=history_count.get(word,0)+1
                            if arm=='installed':return installed_attention(*values,**opts)
                            return mod.matched_attention(*values,**opts)
                        captured=[]
                        original=policy.implementation
                        def observed(name):
                            if torch.cuda.is_current_stream_capturing():captured.append(name)
                            return original(name)
                        policy.implementation=observed
                        fused.matched_attention=dispatch
                        holder={}
                        def factory(config):
                            src=extra['engine'](config)
                            if a.mode!=RAW:
                                src.v.set_spin(a.mode==TILE);src.v.set_inline_post(a.mode==TILE)
                            holder['src']=src
                            return src
                        torch.manual_seed(100000*b+h)
                        args.p4='5a' if a.mode==BASIC else 'tile'
                        # For anchors absent from the published score table compare eight real slot generations
                        # to independently unpacked BF16. Also repeat this check on representative release cases.
                        args.verify_banks=banks.verify if rep==0 and ((b,h) not in reference or (b,h) in ((1,512),(1,4096),(4,1024))) else None
                        try:
                            stats=cell(model,cfg,a.mode,[h]*b,[1024]*b,args,{a.mode:factory})
                        finally:
                            policy.implementation=original
                        src=holder['src']
                        if len(history_count)!=1 or next(iter(history_count))&63!=WAIT[a.mode] or sum(history_count.values())!=cfg.layers:
                            raise ValueError(f'Incorrect native wait or missing layer {history_count}')
                        if arm=='installed' and captured!=[route]*cfg.layers:raise ValueError(f'Incorrect graph route {captured}')
                        values=dict(score_sha256=stats['score_sha256'],candidate_ids_sha256=digest(model.last_items),
                                    variant_slots_sha256=src.user_hash,packed_bank_sha256=bank_hash(cfg.heads,cfg.head_dim,1),
                                    bytes=stats['bytes'],publication_rows=getattr(src,'tile_rows',0))
                        if not (stats['check_bad_words']==0 and stats['score_count']==b*1024*8 and stats['bytes']==size(b,h)):
                            raise ValueError(f'Bad RDMA payload/score count {b,h,route}')
                        if (b,h) in reference and any(str(values[k])!=str(reference[b,h][k]) for k in values):
                            raise ValueError(f'Published input/score/payload mismatch {a.model,b,h,route,values}')
                        if values!=score_map.setdefault((b,h),values):raise ValueError('Unmatched compared arms')
                        if args.verify_banks and len(stats.get('reference_digests',[]))!=8:raise ValueError('Missing stock references')
                        row=dict(model=a.model,B=b,H=h,C=1024,workflow='fetch',mode=a.mode,arm=arm,producer=route,
                                 block=rep,host_mean_ms=fmean(stats['host_samples_ms']),n=stats['n'],
                                 host_samples_ms=stats['host_samples_ms'],reference_digests=stats.get('reference_digests',[]),
                                 wait_word=next(iter(history_count)),captured_layers=sum(history_count.values()),
                                 captured_policy=captured,job=os.environ['SLURM_JOB_ID'],binary_sha256=hashes[route],
                                 gpu=str(torch.cuda.get_device_properties(0).uuid),nodes=os.environ['SLURM_JOB_NODELIST'],
                                 policy_sha256=policy_hash,manifest_sha256=manifest_hash,**values)
                        from registers import parse_route
                        base,row['producer_reg'],row['math_reg']=parse_route(route)
                        if base.startswith('bd-'):
                            from boundary import plan
                            layout=plan(base,h,128 if a.model=='S' else 64)
                            row.update(shared_tile_mask=layout.mask,shared_token_runs=layout.runs,
                                       shared_native_tiles=layout.shared_tiles,native_tiles=layout.tiles)
                        print(json.dumps(row,separators=(',',':')),file=stream,flush=True)
                        print(a.model,b,h,arm,route,round(row['host_mean_ms'],4),flush=True)
                        model.probe_output=None;del holder,src
    grid.run_grid=run
    def size(b,h):return b*cfg.layers*2*((h+63)//64)*block_bytes(cfg.heads,cfg.head_dim,1)
    gib=lambda n:str(max(1,(n+(1<<30)-1)//(1<<30)))
    sys.argv=['p2.py','--transport','raw' if a.mode==RAW else 'verbs','--p4','5a' if a.mode==BASIC else 'tile',
              '--nqp','4','--tuned','--label','engine','--C','1024','--isolated','--clock','host','--budget-s','.14',
              '--min-iters',str(a.min_iters),'--max-iters',str(a.max_iters),'--out',str(a.output)+'.unused',
              '--local-gb',gib(max(size(b,h) for b,h in cases)),'--pool-gb',gib(max(size(32,h) for b,h in cases))]
    p2.main()
if __name__=='__main__':main()
