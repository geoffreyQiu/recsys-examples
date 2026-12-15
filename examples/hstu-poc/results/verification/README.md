# Release verification

## BF16 history fetch

Slurm job 6887763 ran the packaged BF16 launchers on one H100/CX-7 pair, using a fresh output directory and a new build of the stock BF16 attention and transport extensions. Model M, four users and 4,096 history tokens require exactly 512 MiB of remote BF16 K/V per request at both 1,024 and 2,048 candidates. Basic CPU verbs, no-relay CPU per-tile verbs and raw GDAKI per-tile each passed the received-KV word check. Resident-GPU KV and full recompute ran as separate controls on the same inference GPU. [Per-mode receipts](bf16-fetch-smoke.csv) · [Published BF16 campaigns](../bf16/README.md)

The original samples and job log are under `work/bf16-release-check-20261215/` on Eos. Each receipt identifies the raw JSONL file and its SHA-256 hash. The campaign matrices retain their original measurements.

## FP8 history fetch and matched BF16 recompute

Slurm job 6887182 built the relocated runtime on Eos and exercised M/B1/H1024 with 1,024 candidates. The three physical fetch paths each transferred 17,039,360 bytes and produced identical outputs across transports. All eight layers captured the expected wait mode. Full recompute separately produced identical scores for stock and both tested register allocations, including the matched 80/208 control. The [verification receipt](h100-smoke.csv) records output and native binary digests. These short replays verify the release entry points. Published performance curves use the held-out campaign measurements.

Original samples and logs are in `work/release-check-20261215/` under the [Eos study root](../../docs/archive.md). The [implementation guide](../../plain/README.md) gives the commands and build prerequisites.
