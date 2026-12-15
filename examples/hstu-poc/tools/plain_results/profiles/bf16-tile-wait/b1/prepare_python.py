"""Install the per-replay collector into this job's private dense-study source copy."""
import sys
from pathlib import Path


def replace(path, old, new):
    content = path.read_text()
    if content.count(old) != 1:
        raise ValueError(f"Expected one instance in {path}: {old}")
    path.write_text(content.replace(old, new))


def prepare(source):
    for path, obj, index in [
        (source / "hstu_poc/kvsource.py", "model", "l"),
        (source / "hstu_poc/model.py", "self", "layer"),
    ]:
        replace(path, f"{obj}.attn_trace.data_ptr() + 32 * {index}",
                f"{obj}.attn_trace[{index}].data_ptr()")
    grid = source / "bench/grid.py"
    replace(grid, "for a in T.attn.tolist()", "for a in T.attn[:, :4].tolist()")
    # Clear the extended buffer outside the timing and before issuing the next request.
    replace(grid, "    for i in range(n_req + 3):\n        torch.cuda.synchronize()",
            "    for i in range(n_req + 3):\n        T.clear_physical()\n        torch.cuda.synchronize()")
    replace(grid, "        out.append(r)\n    tracer[0] = None", '''
        r["epoch_ns"] = off + t0
        r["ctas"] = T.read_physical(gt, off + t0)
        r["variant"] = (i + 1000) % src.variants
        out.append(r)
    # Check the actual instrumented graph on the same fixed input as the deployed anchor.
    T.clear_physical()
    torch.cuda.synchronize()
    pre(8000)
    g.replay()
    post(8000)
    torch.cuda.synchronize()
    import hashlib
    scores = model.probe_output.detach().contiguous()
    T.fixed_score_sha256 = hashlib.sha256(scores.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    tracer[0] = None''')
    replace(grid, "return out, dict(offset_ns=off,", "return out, dict(fixed_score_sha256=T.fixed_score_sha256, offset_ns=off,")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
