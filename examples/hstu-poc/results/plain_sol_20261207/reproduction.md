# Reproducing the isolated latency comparison

The existing job outputs can be analyzed on a CPU. Running the workload again requires two Eos H100 nodes with the mounted project, existing PyTorch image, InfiniBand devices and GDRCopy support. All rates in the report use decimal GB/s. History lengths and batch dimensions are exact integers.

## Analyze the existing evidence

The [portable analysis sources](../../tools/plain_sol/) and [exported kernel and host timelines](study.md) accompany the report. The [capture manifest](../eos-captures.md) identifies the exact native profiles and per-cell inputs on Eos. To audit the published tables against those inputs, run from `examples/hstu-poc` on Eos:

```sh
campaign=/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/plain_sol_20261207
output=$(mktemp -d)
cp -r results/plain_sol_20261207/. "$output/"
python3 tools/plain_sol/verify_export.py "$campaign" "$output" --strict
```

The shared project root is `/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma`. The completed campaign is under `work/plain_sol_20261207`. Its `measurements/` directory holds compressed per-cell JSON with the untraced host observations, calibration, CPU calls, layer stamps and tile publications. `profiles/` holds Nsight Systems reports and exported SQLite databases. `matched_inputs/`, `ideal/` and `order/` hold individual observations from the physical matched-input, ideal tile-release and execution-order controls. All profiled forwards are isolated, with no serving traffic. [Campaign files](../../tools/plain_sol/) · [Source and reproduction bundle](reproduction.zip)

Use Python 3.10 or newer. The extraction and consistency checks use the standard library and the project's `tools/sol.py`. The static figures require Matplotlib. Run from the campaign directory using a fresh output directory.

```sh
ROOT=/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma
CAMPAIGN="$ROOT/work/plain_sol_20261207"
OUT=/tmp/hstu-sol-analysis
mkdir -p "$OUT"
cd "$CAMPAIGN"
python3 analyze.py "$ROOT" "$CAMPAIGN" "$OUT"
python3 kernels.py "$OUT" "$CAMPAIGN"/profiles/*.sqlite
python3 kernels.py "$OUT/order-native" "$CAMPAIGN/order_profiles/order.sqlite"
python3 order_export.py "$CAMPAIGN" "$OUT"
python3 verify_export.py "$CAMPAIGN" "$OUT" --strict
python3 causes.py "$OUT"
python3 report.py "$OUT"
python3 casebook.py "$OUT"
MPLCONFIGDIR="$OUT/mpl-cache" python3 plots.py "$OUT"
```

Each shape uses the same inference GPU UUID for verbs, recompute and local hit. The audit checks the original byte counts, zero incorrect sampled KV words, agreement between raw requests and reported means, matching case sets, GPU and host duration closure, each layer's native attention kernel, and the actual-KV/score checks. The report's relative links to the original technical notes and campaign resolve when the output sits under `results/` in the shared project.

## Remeasure on Eos

Use a new empty campaign directory. Extract the experiment scripts and `plan.json` from the bundle there. `SOL_POC` points at the measured POC checkout staged at `work/serving_t4s_20261204`. Despite the directory name, the executed entry points are the isolated plain-run `bench/grid.py` and `bench/p2.py`. The six main workload/transport source files were checked against the current canonical POC. The bundle includes the measured POC source files, their hashes, and the hashes of the compiled extension and attention library. The Slurm script specifies the original build directories, container, source-built NCCL, GPU/NIC pairing and placement.

```sh
sbatch --parsable --output=plain-sol-%j.log measure.sbatch confirm1 kernels confirm2 grid
```

The study uses one two-node allocation and one GPU/NIC pair. The reference steps pin to its inference node. Fetch uses the same GPU and a registered 40 GiB NUMA-local host pool on the second node. The primary grid rotates eight user sets. Kernel traces use the stock forward graph, with NVTX ranges and Nsight CUDA graph-node tracing. In the trace pass only, the host waits with event synchronization to keep profiler query traffic bounded. Primary latency retains the ordinary busy-poll completion boundary.

- `confirm1` and `confirm2` reverse workflow and cell order for 40 focused shapes, including all eleven original losses left open by the wire-floor test. `grid` covers the original 214 feasible shapes. Distinct requests and trials are preserved in the raw output.
- `fine` uses seven 256-token-spaced lengths around each of six preliminary upper crossings, reusing already-selected cases. The six centers and the 36 additional points are in the plan. Native kernel profiling covers the focused, fine, remaining original, and additional order-control shapes in disjoint groups.
- `ideal.py` builds the deadline-gated attention variant into the campaign's own `ideal_build/`. It uses the original tile-size rule, descending history-read order, layer count, BF16 byte count and 49.685 GB/s payload clock. It runs four GPU graphs on actual matched K/V and compares their candidate scores. The all-ready twin uses the same compiled gate. The ordinary attention build remains the source for the measured physical workflow.
- `matched.py` builds real K/V once on the storage side, copies it into host memory before timing, and uses the four-QP, split-post, no-relay transport. It compares all history elements and every candidate score with the local and recompute references. It rotates the order of the three graph replays. `paired_order.py` repeats the comparison both in single-workflow blocks and in alternating blocks, on the same captured graphs, with CPU-side NVML clock/power sampling. It adds intermediate history lengths until observed upper sign-change brackets in its sweep resolve to 256 tokens. `order-shapes.json` and `extra-order.json` record the adaptive outcome for this allocation.
- A replay of the analysis using saved observations reproduces the reported values. Fresh measurements can choose neighboring crossing intervals, particularly at small margins. An independently allocated node pair may also change those intervals.
- `order_profile.py` repeats M/B1/4,096, M/B1/14,336 and M/B8/14,336 with Nsight tracing the same real-KV graphs under both execution orders. Ordered CPU API calls and native node times are in `order-native/`. The last ideal-control pass also measures every primary fetch loss that still leaves headroom at peak payload bandwidth.
- After the main ideal controls, `publisher.py` runs a second peak-delivery comparison against the unmodified production attention binary. One thread on a separate CUDA stream writes stock sequence-tagged progress words at exact byte deadlines. The device records the actual publication time for each tile. The producer is armed before measurement, and wait flags are reset outside the measured region. The scored forward graph begins with a GPU time stamp and ends after the scoring head. The all-ready twin uses the stock flags pre-set before launch. Observations are under `publisher/`.
