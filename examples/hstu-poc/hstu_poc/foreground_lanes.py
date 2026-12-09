"""Independent foreground CUDA lanes for the high-demand serving experiment."""
import torch
from .recompute_dispatch import BurstDispatch


class ForegroundLanes(BurstDispatch):
    def __init__(self, main, secondary_lanes):
        self.servers = (main, *(d.servers[1] for d in secondary_lanes))
        self.streams = (torch.cuda.current_stream(), *(d.streams[1] for d in secondary_lanes))
        self.events = tuple(torch.cuda.Event() for _ in self.servers)
        self.secondary_cap = min(max(s.buckets) for s in self.servers[1:])

    def reset(self):
        for srv in self.servers[1:]:
            srv.output_errors.zero_()

    def available(self, inflight):
        occupied = {batch['lane'] for batch in inflight}
        return next((i for i in range(len(self.servers)) if i not in occupied), None)

    def promote_ready(self, inflight):
        if len(inflight) < 2 or inflight[0]['done'].query():
            return
        for i in range(1, len(inflight)):
            if inflight[i]['done'].query():
                inflight.rotate(-i)
                return
