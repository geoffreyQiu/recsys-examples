"""Compare simultaneous graph outputs with shared and distinct capture stream handles."""
import sys
import torch
from foreground_study import stress
from hstu_poc.serving2 import RecomputeServer
from hstu_poc.recompute_dispatch import BurstDispatch
from recompute_campaign import configure
from util_pilot import preflight,server
lane=int(sys.argv[1]);configure(lane)
with torch.inference_mode():
    primary=server('L',8192,4,'queries_pos')
    primary_capture=torch.cuda.graph.default_capture_stream
    assert preflight(primary)==0
    for shared in (True,False):
        capture=primary_capture
        while not shared and capture.cuda_stream==primary_capture.cuda_stream:
            capture=torch.cuda.Stream()
        secondary=RecomputeServer(primary.model,primary.cfg,8192,256,max_batch=1,depth=2,slo_ms=2000,
                                  verify_outputs=True,readout='queries_pos',capture_stream=capture)
        assert preflight(secondary)==0
        dispatcher=BurstDispatch(primary,secondary,capture)
        print('shared_capture',shared,'primary',primary_capture.cuda_stream,'secondary',capture.cuda_stream,
              'overlap_errors',[stress(dispatcher) for _ in range(4)],flush=True)
        secondary.close();del dispatcher,secondary
