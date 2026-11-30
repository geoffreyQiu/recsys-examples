# Weight Sharing for Parallel AOTI Instances in Triton

The HSTU KV-cache demo runs two instances of one AOTInductor (AOTI) package
on one GPU (`count: 2`). This note shows how the Triton PyTorch backend's
`ENABLE_WEIGHT_SHARING` interacts with those instances, and proposes a backend
change so that the instances share weights and still run in parallel.

## pytorch_backend a979df0

| `ENABLE_WEIGHT_SHARING` | AOTI loaders per GPU | `num_runners` | Instances |
|---|---|---|---|
| off (default) | one per instance | 1 | Run in parallel; each loads its own copy of the AOTI constants (the weights). |
| on | one, shared | 1 | Share the weights; their runs take turns. |

A loader created with `num_runners=1` holds one AOTI model. A second `run`
waits until the GPU work of the run in progress has finished, so the instances
run one at a time.

## Proposed change

[`pytorch_backend_weight_sharing_runners.patch`](./pytorch_backend_weight_sharing_runners.patch)
changes `src/pt2/model_state.cc` at a979df0. With `ENABLE_WEIGHT_SHARING`, the
shared loader is created with `num_runners` equal to the number of instances
that the instance groups place on its GPU. AOTI then builds that many models
in the loader's runner. The models share one constant map, and a run waits
only when every model is busy, so the instances share the weights and run in
parallel.

To build it, follow Step 5.1 of the
[setup guide](../guide_to_hstu_aoti_inference_setup.md#step-51-build-the-modified-triton-pytorch-backend)
and apply the patch after the checkout:

```bash
cd pytorch_backend && git checkout a979df0
git apply ${HSTU_DIR}/inference_aoti/weight_sharing/pytorch_backend_weight_sharing_runners.patch
```

Then enable sharing in the model config:

```text
parameters {
  key: "ENABLE_WEIGHT_SHARING"
  value: { string_value: "true" }
}
```

The Triton log then reports `Creating model loader for GPU device cuda:0 with 2 runner(s)`.

## Results

A100 80GB PCIe, HSTU KV-cache demo with the 40 GB CPU tier, batch size 8,
pytorch_backend a979df0. Columns: wall time per Triton call (ms, lower is
better), mean over the demo's three user sets.

| Configuration | GPU memory after load | Miss | GPU hit | CPU hit |
|---|---|---|---|---|
| One instance, one request in flight (reference) | 4,630 MiB | 76.5 | 6.1 | 25.6 |
| Two instances, sharing off | 4,680 MiB | 49.0 | 10.9 | 20.9 |
| Two instances, sharing on | 4,630 MiB | 76.3 | 4.8 | 24.0 |
| Two instances, sharing on, patched | 4,630 MiB | 51.4 | 9.3 | 21.7 |

- Sharing on without the patch is no faster than one instance on misses. With
  the patch it matches sharing off and saves the second copy of the AOTI
  constants: 48.5 MiB for HSTU (50 MiB measured), 16 MiB of dense parameters
  and a 32.5 MiB embedding index table.
- Sharing on beats the two parallel configurations on GPU hits only because
  its misses are slower. In the parallel runs, misses produce CPU-tier
  publications faster than the KV-cache runtime's publication backlog accepts;
  the rest is published on the users' GPU-hit requests and slows them. The
  patch does not change this. Sharing on is faster than one instance because
  two requests are in flight and only the AOTI runs take turns.
- CPU hits are bound by host-to-device copies (about 350 MiB per batch here),
  so a second instance adds little.
- Responses were identical to the exported logits in all configurations.

## Caveats for an upstream change

- The patch changes the meaning of `ENABLE_WEIGHT_SHARING`: instances that took
  turns now run concurrently. That is safe only for graphs that never write
  their constants. HSTU's 26 constants (48.5 MiB) are read-only. Upstream,
  concurrency should be a separate opt-in, for example a runner-count
  parameter that defaults to 1.
- The models share the runner's proxy executor. It copies its argument stack
  on each call, so it is safe for graphs without TorchBind objects; HSTU has
  none.
- `num_runners` is computed from the instance groups when the model loads.
  Duplicate `gpus` entries, or instance-group changes applied without a
  reload, can leave fewer models than instances: slower, still correct.
- Only the AOTI constants are shared. Intermediates are allocated per run from
  the CUDA caching allocator, which caches them per stream, so each instance
  keeps its own working memory: 38,800 MiB after traffic with two instances,
  31,402 MiB with one.
