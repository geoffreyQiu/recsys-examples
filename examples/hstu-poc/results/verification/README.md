# Release verification

Slurm job 6887182 built the relocated runtime on Eos and exercised M/B1/H1024 with 1,024 candidates. The three physical fetch paths each transferred 17,039,360 bytes and produced identical outputs across transports. All eight layers captured the expected wait mode. Full recompute separately produced identical scores for stock and both tested register allocations, including the matched 80/208 control. The [verification receipt](h100-smoke.csv) records output and native binary digests. These short replays verify the release entry points. Published performance curves use the held-out campaign measurements.

Original samples and logs are in `work/release-check-20261215/` under the [Eos study root](../../docs/archive.md). The [implementation guide](../../plain/README.md) gives the commands and build prerequisites.
