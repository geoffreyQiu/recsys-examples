"""Record the selected native attention kernel in captured full-recompute inference graphs."""
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
import grid
from prepare import BASE,HEAD,META,CTAS,SIZE,P

ROOT=Path(__file__).resolve().parent
OUT=Path(sys.argv[1])
state={}
def sha(t): return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
def snapshot(graph,model,items,acts):
    shape=state['shape'];kind=state['kind'];cfg=model.cfg;h=state['h'];nr=(h+1024)//128
    buf=state['buf']
    item0=items.clone(); act0=acts.clone()
    # Position, lengths, weights and physical graph storage are held fixed. Three
    # additional workload inputs and all original scores are checked independently.
    scores=[];times=[];arrays=[]
    qcases=[nr-1,h//128,h//128-1]
    if kind=='stock':
        pattern=[(0,-1,i) for i in range(4)]
    elif kind=='detail':
        pattern=[(0,-1,i) for i in range(4)]+[(1,q,bank) for q in qcases for bank in range(4)]
    else:
        pattern=[(mode,q,bank) for bank in range(4) for q in qcases for mode in ((i+bank)%6 for i in range(6))]
    for rep,(mode,q,bank) in enumerate(pattern):
        if bank==0:
            items.copy_(item0);acts.copy_(act0)
        else:
            gen=torch.Generator(device='cuda').manual_seed(32500+h+bank)
            items.copy_(torch.randint(0,cfg.n_items,items.shape,device='cuda',generator=gen))
            acts.copy_(torch.randint(0,cfg.n_actions,acts.shape,device='cuda',generator=gen))
        if buf is not None:
            buf.zero_();buf[:,0]=mode;buf[:,1]=nr-1-q if q>=0 else 200
        graph.replay();torch.cuda.synchronize()
        ev0,ev1=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        ev0.record();graph.replay();ev1.record();ev1.synchronize()
        t=ev0.elapsed_time(ev1)*1000;out=sha(model.probe_output)
        if kind=='stock':scores.append(out)
        else:
            ref=json.loads((OUT/f'{shape}-stock.json').read_text())['bank_score_sha256']
            if out!=ref[bank]:raise RuntimeError((shape,kind,rep,'candidate score mismatch'))
            arrays.append(buf.cpu().numpy().copy())
        times.append(dict(rep=rep,mode=mode,q=q,bank=bank,event_us=t,digest=out))
    if arrays:np.savez_compressed(OUT/f'{shape}-{kind}.npz',traces=np.stack(arrays))
    state['times']=times;state['scores']=scores
def entry():
    src=inspect.getsource(grid.run_cell)
    anchor='    res["score_count"] = scores.numel()'
    assert src.count(anchor)==1
    src=src.replace(anchor,anchor+'\n    snapshot(g,model,items,acts)')
    ns={**vars(grid),'snapshot':snapshot};exec(compile(src,'<full recompute trace>','exec'),ns)
    return ns['run_cell']
def load(cap,kind):
    ns='hpoc_wire128_bfreg'+str(cap)
    if kind=='stock':
        p=BASE/f'bfreg{cap}/objects/128'/(ns+'.so')
    else:
        ns+='_recompute_'+kind;p=ROOT/'build'/f'{kind}{cap}'/(ns+'.so')
    torch.ops.load_library(str(p));op=getattr(torch.ops,ns)
    op.set_wire(0,0,0,0,0,0)
    return op,hashlib.sha256(p.read_bytes()).hexdigest()
@torch.inference_mode()
def main():
    run=entry()
    with (P/'results/fp8_followup_c1024/recompute-selected.csv').open() as f:
        release={(r['model'],int(r['H'])):r for r in csv.DictReader(f) if r['B']=='1'}
    for m in 'SM':
        torch.manual_seed(19231);model=grid.HSTU(grid.CONFIGS[m]);cfg=model.cfg
        head=model.head
        def save_head(x):
            model.probe_output=head(x);return model.probe_output
        model.head=save_head
        for h in (512,1024,2048):
            shape=f'{m}-h{h}';rr=release[m,h];steady=rr['score_sha256'];cap=int(rr['producer_cap'])
            for kind in ('stock','detail','sparse'):
                op,ident=load(cap,kind); op.set_kv_wait(0,0,0,False,0)
                if kind=='stock' and ident!=rr['binary_sha256']:raise RuntimeError((shape,ident,rr['binary_sha256']))
                buf=None if kind=='stock' else torch.zeros((cfg.layers,SIZE if kind=='detail' else HEAD+CTAS*META),dtype=torch.int64,device='cuda')
                if buf is not None:buf[:,1]=200
                captured=[]
                def attention(q,k,v,cuq,cuk,mq,mk,targets,layer=None):
                    ptr=0
                    if torch.cuda.is_current_stream_capturing():
                        i=len(captured);captured.append(layer)
                        if buf is not None:ptr=buf[i].data_ptr()
                    op.set_kv_wait(0,0,0,False,ptr)
                    return op.hstu_varlen_fwd_90(q,k,v,cuq,cuk,None,None,mq,mk,cfg.max_len,None,targets,1,-1,0,model.alpha,None,None,-1,0)[0]
                model.attention=attention;torch.manual_seed(100000+h)
                state.update(kind=kind,shape=shape,h=h,buf=buf)
                args=SimpleNamespace(isolated=True,eager=False,clock='host',sync=False,ext=False,min_iters=24,max_iters=24,budget_s=.08)
                data=run(model,cfg,'recompute',[h],[1024],args,{})
                if data['score_sha256']!=steady or len(captured)!=cfg.layers:raise RuntimeError((shape,kind,data['score_sha256'],steady,captured))
                if kind=='stock' and (len(set(state['scores']))!=4 or state['scores'][0]!=steady):raise ValueError('Input bank score check')
                payload=dict(model=m,H=h,B=1,C=1024,kind=kind,cap=cap,layers=cfg.layers,binary_sha256=ident,
                    released_sha256=rr['binary_sha256'],released_score=steady,score_sha256=data['score_sha256'],
                    stock_host_us=float(rr['host_mean_ms'])*1000,samples_host_us=[x*1000 for x in data['host_samples_ms']],
                    bank_score_sha256=state['scores'],samples=state['times'],job=os.environ['SLURM_JOB_ID'],gpu=str(torch.cuda.get_device_properties(0).uuid))
                (OUT/f'{shape}-{kind}.json').write_text(json.dumps(payload)+'\n')
                print(shape,kind,len(state['times']),'runs, release score confirmed',flush=True)
if __name__=='__main__':main()
