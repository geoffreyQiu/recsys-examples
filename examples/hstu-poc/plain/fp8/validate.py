"""Compare native packed-history attention with stock HSTU on paired BF16 inputs."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from codec import GROUPS, pack, unpack
from fused import attention
from hstu_poc.model import Batch, CONFIGS, HSTU


def metrics(x, ref):
    assert x.shape == ref.shape
    actual = x.float().flatten()
    reference = ref.float().flatten()
    error = actual - reference
    assert torch.isfinite(error).all(), "non-finite output or reference"
    stride = max(1, (error.numel() + 999999) // 1000000)
    levels = torch.tensor([.5, .95, .99], device=x.device)
    percentiles = torch.quantile(error[::stride].abs(), levels).tolist()
    assert x.dtype==ref.dtype==torch.bfloat16
    both_bits_differ=(x.contiguous().view(torch.int16)!=ref.contiguous().view(torch.int16)).sum().item()
    return dict(n=error.numel(), different=torch.count_nonzero(error).item(), bit_different=both_bits_differ,
                rel_l2=(error.norm() / reference.norm().clamp_min(1e-12)).item(),
                rmse=error.square().mean().sqrt().item(), mae=error.abs().mean().item(),
                max_abs=error.abs().max().item(), p50_abs=percentiles[0],
                p95_abs=percentiles[1], p99_abs=percentiles[2],
                cosine=F.cosine_similarity(actual, reference, dim=0).item())


def stock(model, q, ck, cv, kh, vh):
    batch, history, heads, dim = kh.shape
    candidates = q.shape[0] // batch
    meta = Batch([history] * batch, [candidates] * batch)
    def scatter(past, current):
        buf = torch.empty((batch, history+candidates, heads, dim), dtype=q.dtype, device=q.device)
        buf[:, :history].copy_(past)
        flat = buf.flatten(0, 1)
        flat.index_copy_(0, meta.q_dst, current)
        return flat
    return model.attention(q, scatter(kh, ck), scatter(vh, cv), meta.cu_q, meta.cu_k,
                           candidates, history+candidates, meta.num_targets)


def test_case(model, q, ck, cv, kh, vh, groups, metadata, output):
    history = kh.shape[1]
    heads, dim = q.shape[1:]
    original = stock(model, q, ck, cv, kh, vh)
    for group in groups:
        pk, pv = pack(kh, group), pack(vh, group)
        dk = unpack(pk, history, heads, dim, group)
        dv = unpack(pv, history, heads, dim, group)
        standard = stock(model, q, ck, cv, dk, dv)
        result = attention(q, ck, cv, pk, pv, history, group)
        impl = metrics(result, standard)
        assert impl['rel_l2'] < .001, (metadata, history, group, impl)
        record = dict(**metadata, H=history, G=group, splits=1, impl=impl,
                      quant=metrics(standard, original), total=metrics(result, original),
                      k=metrics(dk, kh) if history else None, v=metrics(dv, vh) if history else None)
        output.write(json.dumps(record) + '\n')


def run(name):
    model = HSTU(CONFIGS[name])
    model.action_emb[0].zero_()
    heads, dim = model.cfg.heads, model.cfg.head_dim
    result = Path('data') / ('accuracy.jsonl' if name == 'M' else f'accuracy-{name}.jsonl')
    result.parent.mkdir(exist_ok=True)
    temp = result.with_suffix('.tmp')
    with temp.open('w') as stream:
        for batch, history, candidates in ((1, 0, 1), (2, 1, 17), (4, 63, 63), (8, 65, 129),
                                           (16, 131, 31), (32, 513, 1024)):
            seed = 390 + history
            torch.manual_seed(seed)
            def rand(*shape):
                return torch.randn(*shape, device='cuda', dtype=torch.bfloat16)
            q, k, v = (rand(batch*candidates, heads, dim) for _ in range(3))
            kh, vh = (rand(batch, history, heads, dim) for _ in range(2))
            if history:
                kh[:, ::17, 1] *= 20
                vh[:, ::37, 2] *= .01
                vh[:, ::13, 3] = 0
            test_case(model, q, k, v, kh, vh, (1, 4, 16, 64),
                      dict(kind='edge', seed=seed, model=name, B=batch, C=candidates), stream)
        for seed in (17, 31, 73):
            for history in (512, 4096, 8192):
                torch.manual_seed(seed)
                candidates = 1024
                batch = Batch([0], [candidates], new=[history])
                ids = torch.randint(0, model.cfg.n_items, (batch.total_k,), device='cuda')
                actions = torch.randint(1, model.cfg.n_actions, (batch.total_k,), device='cuda')
                actions[history:] = 0
                x = model.embed(ids, actions, batch.pos_full)
                for layer in range(model.cfg.layers):
                    u, v, q, k = model.uvqk(layer, x)
                    if layer in (0, (model.cfg.layers-1)//2, model.cfg.layers-1):
                        test_case(model, q[history:], k[history:], v[history:],
                                  k[:history][None], v[:history][None], GROUPS,
                                  dict(kind='model', seed=seed, model=name, B=1, C=candidates,
                                       layer=layer), stream)
                    a = model.attention(q, k, v, batch.cu_q, batch.cu_k,
                                        batch.max_q, batch.max_k, batch.num_targets)
                    x = model.finish(layer, a, u, x)
                print('attention check', name, seed, history, flush=True)
    temp.replace(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=tuple('SML'), required=True)
    args = parser.parse_args()
    with torch.inference_mode():
        run(args.model)
