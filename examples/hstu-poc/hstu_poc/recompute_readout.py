"""Candidate-only final-layer readout. All history K/V are rebuilt on each call."""
import torch


class CandidateReadout:
    def __init__(self, model, batch, mode):
        self.model, self.batch, self.mode = model, batch, mode
        self.candidates = batch.cand_in_full
        lengths = torch.tensor([0, *batch.cand], device=self.candidates.device, dtype=torch.int32)
        self.offsets = lengths.cumsum(0, dtype=torch.int32)
        self.max_candidates = max(batch.cand)

    def __call__(self, x):
        model, b = self.model, self.batch
        last = model.cfg.layers - 1
        for i in range(last):
            u, v, q, k = model.uvqk(i, x)
            a = model.attention(q, k, v, b.cu_full, b.cu_full, b.max_k, b.max_k, b.num_targets, layer=i)
            x = model.finish(i, a, u, x)
        u, v, q, k = model.uvqk(last, x)
        c = self.candidates
        if self.mode in ('queries','scatter'):
            a = model.attention(q.index_select(0,c), k, v, self.offsets, b.cu_full,
                                self.max_candidates, b.max_k, b.num_targets, layer=last)
        else:
            a = model.attention(q,k,v,b.cu_full,b.cu_full,b.max_k,b.max_k,b.num_targets,layer=last).index_select(0,c)
        if self.mode == 'scatter':
            # Preserve the original projection shape and GEMM algorithm for every candidate.
            full_attention = torch.zeros_like(q, memory_format=torch.contiguous_format)
            full_attention.index_copy_(0,c,a)
            return model.head(model.finish(last,full_attention,u,x).index_select(0,c))
        return model.head(model.finish(last, a, u.index_select(0,c), x.index_select(0,c)))


class PreparedPositions:
    """Reuse weight-derived position features for a fixed shape; token features remain per request."""
    def __init__(self, model, batch):
        self.model=model
        self.count=batch.B
        self.uniform=len(set(batch.k_len))==1
        pos=batch.pos_full[:batch.k_len[0]] if self.uniform else batch.pos_full
        self.pos=model.pos_emb[model.bucket(pos)]

    def __call__(self, items, actions):
        import torch.nn.functional as F
        model=self.model
        features=(model.item_emb[items]+model.action_emb[actions]) @ model.w_in
        if self.uniform:
            features=(features.view(self.count,-1,model.cfg.hidden)+self.pos).view(-1,model.cfg.hidden)
        else:
            features=features+self.pos
        return F.layer_norm(features,(model.cfg.hidden,))
