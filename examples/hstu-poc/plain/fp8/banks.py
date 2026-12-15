"""Verify rotating physical pool slots after isolated host-clock timing."""
import hashlib

import torch
from codec import unpack

def verify(graph, pre, post, src, model, items, batch, scores):
    history = batch.hist[0]
    b = batch.B
    cfg = model.cfg
    traces = []
    for generation in range(src.variants):
        pre(8000+generation)
        graph.replay()
        post(8000+generation)
        torch.cuda.synchronize()
        physical = scores.clone()
        assert src.cur==generation
        def kv(i):
            planes = []
            for packed in src.expected_layer(generation,i):
                past = unpack(packed,history,cfg.heads,cfg.head_dim,1)
                x = past.new_empty((b,history+1024,cfg.heads,cfg.head_dim))
                x[:,:history].copy_(past)
                planes.append(x.flatten(0,1))
            return planes
        reference = model.forward_cached(model.embed(items,None,batch.pos_q),batch,kv)
        assert torch.equal(physical.view(torch.int16),reference.contiguous().view(torch.int16)), (cfg.name,b,history,generation)
        traces.append(hashlib.sha256(physical.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
        model.probe_output=scores
    pre(8000)
    graph.replay()
    post(8000)
    torch.cuda.synchronize()
    return traces
