"""Check packed bytes against the E4M3FN value table and nearest-even rounding."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from codec import GROUPS, ROWS, pack, unpack


def magnitudes():
    code = np.arange(127)
    exponent = code // 8
    mantissa = code % 8
    return np.where(exponent == 0, mantissa * 2.0**-9,
                    (1 + mantissa / 8) * 2.0**(exponent - 7)).astype(np.float32)


def reference(values, group):
    b, h, heads, d = values.shape
    blocks = (h + ROWS - 1) // ROWS
    padded = np.zeros((b, blocks * ROWS, heads, d), dtype=np.float32)
    padded[:, :h] = values
    x = padded.reshape(b, blocks, ROWS, heads, d).transpose(0, 1, 3, 2, 4)
    x = x.reshape(b, blocks, heads, ROWS // group, group, d)
    peak = np.max(np.abs(x), axis=(-1, -2))
    scale = np.where(peak == 0, np.float32(1), np.maximum(peak / np.float32(448),
                    np.finfo(np.float32).tiny)).astype(np.float32)
    normalized = np.abs(x / scale[..., None, None])
    levels = magnitudes()
    upper = np.clip(np.searchsorted(levels, normalized), 0, len(levels) - 1)
    lower = np.maximum(upper - 1, 0)
    d0 = normalized - levels[lower]
    d1 = levels[upper] - normalized
    use_lower = (d0 < d1) | ((d0 == d1) & (lower % 2 == 0))
    index = np.where(use_lower, lower, upper)
    codes = index.astype(np.uint8) | (np.signbit(x).astype(np.uint8) << 7)
    raw = np.concatenate((codes.reshape(b, blocks, -1),
                          scale.copy(order='C').view(np.uint8).reshape(b, blocks, -1)), axis=2)
    decoded = np.copysign(levels[index], x) * scale[..., None, None]
    decoded = decoded.reshape(b, blocks, heads, ROWS, d).transpose(0, 1, 3, 2, 4)
    return raw, decoded.reshape(b, blocks * ROWS, heads, d)[:, :h]


def main(device):
    torch.manual_seed(711)
    rows = []
    for heads, d, h in ((4, 128, 65), (4, 256, 127), (8, 256, 129)):
        x = torch.randn(2, h, heads, d).bfloat16()
        x[:, :, 1].zero_()
        x[0, 0, 0].zero_()
        # Unit scale and exact ties across subnormal/normal and exponent boundaries.
        vals = magnitudes()
        midpoint = (vals[:-1] + vals[1:]) / 2
        x[0, 0, 0, :126] = torch.from_numpy(midpoint)
        x[0, 0, 0, -2:] = torch.tensor([448., -0.])
        x[0, 1, 0] = -x[0, 0, 0]
        x[0, :, 2] = torch.tensor(torch.finfo(torch.bfloat16).tiny)
        x[0, :, 2, 0] = torch.tensor(2.0**-133)
        x[1, :, 2, :2] = torch.tensor([torch.finfo(torch.bfloat16).max, -torch.finfo(torch.bfloat16).max])
        for invalid in (torch.inf, -torch.inf, torch.nan):
            bad = torch.tensor([[[[invalid]]]], dtype=torch.bfloat16)
            try:
                pack(bad.to(device))
            except ValueError:
                pass
            else:
                raise AssertionError('nonfinite KV accepted')
        for group in GROUPS:
            packed = pack(x.to(device), group)
            expected, decoded = reference(x.float().numpy(), group)
            actual=packed.cpu().numpy()
            if not np.array_equal(actual,expected):
                indices=np.argwhere(actual!=expected)
                size=heads*ROWS*d
                print("wire mismatch",heads,d,h,group,"codes",int((indices[:,-1]<size).sum()),
                      "scale bytes",int((indices[:,-1]>=size).sum()),
                      [(ix.tolist(),int(actual[tuple(ix)]),int(expected[tuple(ix)])) for ix in indices[:6]],flush=True)
            np.testing.assert_array_equal(actual, expected)
            expected_bf16 = torch.from_numpy(decoded.copy()).bfloat16()
            assert torch.equal(unpack(packed, h, heads, d, group).cpu(), expected_bf16)
            rows.append(dict(heads=heads, head_dim=d, history=h, group=group, checked_bytes=packed.numel()))
    output = Path('data')
    output.mkdir(exist_ok=True)
    (output / ('codec-checked.json' if device=='cpu' else 'codec-checked-cuda.json')).write_text(json.dumps(rows, indent=2) + '\n')
    print(f"Verified {sum(r['checked_bytes'] for r in rows):,} packed bytes across {len(rows)} cases.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    main(parser.parse_args().device)
