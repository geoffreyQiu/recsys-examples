"""Quick correctness check on an isolated GPU inside an existing job."""
import sys
import json
from util_pilot import BASE
import torch
from foreground_study import attach,stress,release
from util_pilot import server,preflight
from recompute_campaign import configure
lane=int(sys.argv[1]);configure(lane)
with torch.inference_mode():
    for m,l in [('S',8192),('L',16384),('M',2048)]:
        srv=server(m,l,4,'stock');assert preflight(srv)==0
        dispatcher=attach(srv,m,l,'stock')
        print(m,l,'simultaneous stream errors',stress(dispatcher),flush=True)
        srv.dispatcher=dispatcher
        q=.8*json.loads((BASE/f'{m}-{l}'/'calibration.json').read_text())['base']
        r=srv.run(q,max(3.,60/q),warmup_s=.6,seed=57331,max_inflight=8,batch_limit=4,fixed_window=True)
        print(m,l,'stream counts',[(int(k),int((r['request_stream']==k).sum())) for k in set(r['request_stream'])],
              'completed',r['completed'],'output errors',r['output_errors'],flush=True)
        if r['output_errors'] or r['completed']!=r['sent']:raise RuntimeError('mixed arrival stress failed')
        release(srv,dispatcher);del srv,dispatcher
