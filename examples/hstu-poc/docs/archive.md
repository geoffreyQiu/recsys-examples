# Eos evidence and recovery

The Git release contains the runnable POC, correctness tests, measurements supporting the published comparisons, and selected figures. Eos retains the original campaign trees, logs, checkpoints, profiles, intermediate implementations and figures. The base directory is `/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma`.

| Eos location relative to the base | Contents |
|---|---|
| `backups/pre-cleanup-20261215/original-poc.tar` | Full pre-cleanup POC working directory, including locally edited documents, ignored files, prebuilt extensions and previously published evidence |
| `backups/pre-cleanup-20261215/original-study-docs.tar` | Original study README, handoffs, documents and figures |
| `backups/pre-cleanup-20261215/` | SHA-256 checksums, original Git HEAD, working-tree patch, status and directory inventory |
| `work/plain_sol_20261207/` | Native same-device profiles, timing samples, matched-input and ideal tile-delivery controls behind the 256-candidate paired study |
| `work/dense_roofline_20261208/`, `work/dense_roofline_sl_20261209/` | Original dense BF16 256-candidate sweeps |
| `work/plain-c1024/`, `work/plain-c2048/` | Native BF16 logs and per-run observations for the two larger candidate counts |
| `work/m4k-wait-trace/`, `work/b1-model-wait-trace/` | Measured BF16 producer and consumer wait traces |
| `work/fp8-followup/`, `work/fp8-cluster/`, `work/fp8-full-c1024/`, `work/fp8-matched/`, `work/fp8-c1024/`, `work/fp8-sol-gap/` | Final FP8 calibration and holdout samples, source generators, native builds, and earlier decoder experiments |
| `work/fp8-b1-gap/`, `work/bf16-b1-recompute-gap/` | Hardware traces and full-replay controls for the twelve profiled fetch and recompute workload cases |
| `work/dense-waits-20261210/full-pause-20261211/` | Paused partial BF16 fine-grid campaign, task ownership, cancellation and restart records |
| `work/serving_t4s_20261204/` | Archived serving, throughput and utilization study |
| `results/`, `logs/`, `docs/`, `tools/` | Original analysis products and site-specific records at their historical project paths |

From the backup directory, `sha256sum -c SHA256SUMS` verifies the original snapshot. Extract a tar into a separate directory to inspect or recover a file. The [C256 capture index](../results/bf16/c256/paired/eos-captures.csv) gives exact relative paths, sizes and hashes of the individual paired-study inputs. Later campaigns include their evidence and provenance alongside their results. The previous remote tip is `90b1aac05843f2916f626d658a3573ed7e9274c4`.
