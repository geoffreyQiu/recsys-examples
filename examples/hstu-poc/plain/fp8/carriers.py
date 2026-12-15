"""Native BF16 candidate destinations. The packed history lives in its own RDMA window."""
def candidate_carriers(batch, config, device):
    import torch
    history,candidates=batch.hist[0],batch.cand[0]
    rows=batch.total_k
    # Every logical view uses the original row indices and contiguous strides.
    # Shift views into otherwise unused history space, only while all candidate
    # intervals remain physically disjoint (including those of the next user).
    per_group=min(2*config.layers,(history+candidates)//candidates)
    lanes=[]
    for first in range(0,2*config.layers,per_group):
        count=min(per_group,2*config.layers-first)
        buf=torch.empty((rows+(count-1)*candidates,config.heads,config.head_dim),
                        dtype=config.dtype,device=device)
        lanes.extend(buf.narrow(0,i*candidates,rows) for i in range(count))
    return list(zip(lanes[::2],lanes[1::2]))
