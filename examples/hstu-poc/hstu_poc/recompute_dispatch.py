"""Submit burst arrivals to a second independent CUDA-graph workspace."""
import torch


class BurstDispatch:
    def __init__(self, main, secondary, secondary_stream):
        self.servers=(main, secondary)
        self.streams=(torch.cuda.current_stream(),secondary_stream)
        self.events=(torch.cuda.Event(),torch.cuda.Event())
        self.secondary_cap=max(secondary.buckets)

    def reset(self):
        self.servers[1].output_errors.zero_()

    def available(self, inflight):
        occupied={b['lane'] for b in inflight}
        return next((i for i in range(2) if i not in occupied),None)

    def submit(self,lane,batch,first):
        graph=self.servers[lane].ex[batch]
        stream=self.streams[lane]
        if lane==0:
            graph.first.fill_(first)
            graph.graph.replay()
            self.events[lane].record(stream)
        else:
            with torch.cuda.stream(stream):
                graph.first.fill_(first)
                graph.graph.replay()
                self.events[lane].record(stream)
        return self.events[lane]

    def promote_ready(self,inflight):
        if len(inflight)==2 and not inflight[0]['done'].query() and inflight[1]['done'].query():
            inflight.rotate(1)
