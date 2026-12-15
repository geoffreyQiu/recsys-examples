# Single-stream GPU-initiated fetch of BF16 history KV

This supplementary 256-candidate campaign compares two raw GDAKI implementations on the same H100/CX-7 pair. The primary BF16 break-even and fastest-transport matrices use `raw.pl.tile`, which posts reads on a side stream and publishes progress from a GPU warp. In `raw.sfg.tile`, the first kernel in the request graph posts all the reads. The attention kernel checks the NIC completion queue entries for each tile. The CPU per-tile reference uses verbs and publishes progress through GDRCopy. [Primary C256 study](../README.md) · [GPU posting kernel](../../../../csrc/raw_gdaki.cu) · [Attention consumer](../../../../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp)

| Single-stream comparison | Faster | Within ±0.46% | Slower |
|---|---:|---:|---:|
| Against side-stream raw GDAKI | 24 | 190 | 0 |
| Against no-relay CPU verbs | 3 | 192 | 19 |

The largest gain over side-stream raw GDAKI was **2.84%**, or **7.38 µs** out of 259.36 µs at S/B1/H1536. CPU per-tile verbs took 245.87 µs at that shape. The table classifies the host-observed mean time of an isolated request. Each CSV percentage is 100 × (single-stream time / comparator time − 1). All three paths passed the final KV data check at each of 214 feasible shapes. L/B32 at H24576 and H32768 exceeded the campaign's memory limits. [Measurements by shape](comparison.csv)

## Reproduce

Slurm job 6725378 used the `ext_v26` transport and `attn_v9` attention builds. Run the reducer from the POC root. It reads the `small` and `full` rank-zero JSONL files for each of the three implementations and checks shape coverage, request clock, KV validation and positive times.

```sh
source_dir=/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/results/p2ss
python3 tools/c256/single_stream.py "$source_dir" /tmp/bf16-single-stream.csv
cmp /tmp/bf16-single-stream.csv results/bf16/c256/single-stream/comparison.csv
```

The same six input files are available in the branch history at commit `90b1aac`, under `examples/hstu-poc/results/p2ss/`. The Eos study also keeps the original campaign and delayed-producer correctness logs. [Archive map](../../../../docs/archive.md)
