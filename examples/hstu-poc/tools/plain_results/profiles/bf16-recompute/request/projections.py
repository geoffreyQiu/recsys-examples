"""Recover the concrete GEMM and companion operation durations for each projection group."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sqlite3
from extract import save

def rows(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return list(csv.DictReader(f))

def main(raw,out):
    summary={(r['model'],r['H']):r for r in rows(out/'summary.csv')}
    symbols={r['symbol_id']:r['symbol'] for r in rows(out/'symbols.csv')}
    grouped=defaultdict(list);types=[]
    copies={}
    for model in ('S','M'):
        db=sqlite3.connect(f"file:{raw}/{model}-nodes.sqlite?mode=ro&immutable=1",uri=True)
        for node,size,direction in db.execute('select distinct graphNodeId,bytes,label from CUPTI_ACTIVITY_KIND_MEMCPY join ENUM_CUDA_MEMCPY_OPER on copyKind=id where graphNodeId!=0'):
            key=(model,str(node));assert copies.get(key,(size,direction))==(size,direction);copies[key]=(size,direction)
        db.close()
    for r in rows(out/'kernels.csv.gz'):
        k=(r['model'],r['H']);p=r['phase'];sym=symbols[r['symbol_id']].lower()
        if r['replay']!=summary[k]['replay'] or p not in ('pre_attention_projection','post_attention_projection'):continue
        n=next((g for t,g in [('layer_norm','layer_norm'),('layernorm','layer_norm'),('gemm','gemm'),('nvjet_','gemm'),('xmma','gemm'),('s168','gemm'),('sm90_x','gemm'),('memcpy','memcpy'),('memset','memset'),('silu','SiLU'),('mul','multiply'),('add','add')] if t in sym),'other')
        if n=='other':raise ValueError(sym)
        grouped[(*k,p)].append((n,float(r['exclusive_us'])))
        copy=copies.get((r['model'],r['node']),('','')) if n=='memcpy' else ('','')
        types.append(dict(model=k[0],B=1,H=k[1],C=1024,phase=p,layer=r['layer'],ordinal=r['ordinal'],replay=r['replay'],
            type=n,us=r['exclusive_us'],actual_node_us=r['duration_us'],grid=r['grid'],block=r['block'],symbol_id=r['symbol_id'],copy_bytes=copy[0],copy_direction=copy[1]))
    outrows=[]
    for (m,h,p),nodes in grouped.items():
        nlayer={'S':3,'M':8}[m];hidden={'S':512,'M':1024}[m]; tokens=int(h)+1024
        ngi=hidden if p=='pre_attention_projection' else hidden
        ngo=4*hidden if p=='pre_attention_projection' else hidden
        work=2*tokens*ngi*ngo
        gemm=[t for n,t in nodes if n=='gemm']
        assert len(gemm)==nlayer
        total=sum(t for _,t in nodes);gemm_us=sum(gemm)
        grouped_types={n:sum(t for nt,t in nodes if nt==n)/nlayer for n in ('layer_norm','SiLU','multiply','gemm','add','memcpy','memset')}
        outrows.append(dict(model=m,B=1,H=h,C=1024,phase=p,rows=tokens,N=ngo,K=ngi,layers=nlayer,nodes_per_layer=len(nodes)/nlayer,
            gemm_GFLOPs_per_layer=work/1e9,gemm_tensor_floor_us=work/(989.4e6),achieved_gemm_TFLOPs=work/(mean(gemm)*1e6),
            bundle_us=total,gemm_us=gemm_us,companion_us=total-gemm_us,**{x+'_us_per_layer':v for x,v in grouped_types.items()}))
    assert len(outrows)==12
    save(out/'projection-components.csv',outrows);save(out/'projection-nodes.csv',types)

if __name__=='__main__':
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('raw',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args();main(a.raw,a.out)
