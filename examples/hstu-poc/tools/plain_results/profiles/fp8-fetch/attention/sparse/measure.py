import csv
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import capture as parent
import torch

def save(graph,pre,post,model,verified):
    if not parent.CAPTURE:return
    buf=parent.session['buffer'];h=parent.session['h'];shape=parent.session['shape']
    if parent.session['next']!=parent.session['cfg'].layers:raise ValueError('Missing native layers')
    rows=[];timings=[]
    # Equal opportunity to see each of the eight rotating banks at every phase.
    desired=3 if h==512 else 0
    codes=[(bank+cycle)%5 for cycle in range(5) for bank in range(8)]
    for i,code in enumerate(codes):
        seq=8800+i
        buf.zero_();buf[:,40].fill_(code);buf[:,41].fill_(desired)
        torch.cuda.synchronize()
        e0,e1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start=time.perf_counter_ns();e0.record();pre(seq);graph.replay();post(seq);e1.record()
        while not e1.query():pass
        host_us=(time.perf_counter_ns()-start)/1000
        host=buf.cpu().numpy()
        get=parent.physical.digest(model.probe_output.detach())
        if get!=verified[i%8]:raise ValueError('Sparse observer changed a bank output')
        timings.append(dict(rep=i,mode=code,seq=seq,host_us=host_us,gpu_us=e0.elapsed_time(e1)*1000,score_sha256=get))
        for layer,a in enumerate(host):
            if not (a[5:35:2]>0).all() or not (a[6:35:2]>=a[5:35:2]).all():raise ValueError('Invalid cluster envelope')
            span=(int(a[6:35:2].max())-int(a[5:35:2].min()))/1000
            for wg in (1,2):
                index=42+2*(wg-1)
                val=[int(x) for x in a[index:index+2]]
                if code and code!=4 and min(val)<=0:raise ValueError('Missing sampled phase totals')
                rows.append(dict(model=parent.sys_orig_model,H=h,rep=i,mode=code,layer=layer,cta=desired,wg=wg,
                                 kernel_span_us=span,history_us=val[0]/1000,candidate_us=val[1]/1000))
    with (parent.OUT/f'{shape}-sparse.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (parent.OUT/f'{shape}-samples.json').write_text(json.dumps(timings,indent=2))
    print('sparse phases and oracles',shape,len(rows),flush=True)

if __name__=='__main__':
    parent.patch.WIDTH=48
    parent.ROOT=Path(__file__).resolve().parent
    parent.save=save
    parent.sys_orig_model=sys.argv[1]
    parent.physical.policy.implementation=lru_cache(None)(parent.Native)
    parent.physical.oracle_cell=parent.traced_cell
    parent.physical.main()
