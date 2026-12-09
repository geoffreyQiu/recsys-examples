# Raw measurement captures on Eos

Paths in the [SHA-256 manifest](eos-captures.csv) are relative to `/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma`. The paths identify the original read-only inputs for reproducing the campaign analyses.

| Campaign | Capture on Eos | Bytes |
|---|---|---:|
| Serving | `work/serving_t4s_20261204/report/dense-serving/dense_observations.tar.gz` | 43,998,493 |
| Serving | `work/serving_t4s_20261204/report/foreground-serving/observations.tar.gz` | 225,987,263 |
| Serving | `work/serving_t4s_20261204/report/high-load-serving/lanes.tar.gz` | 56,920,018 |
| Serving | `work/serving_t4s_20261204/report/high-load-serving/observations.tar.gz` | 134,118,955 |
| Serving | `work/serving_t4s_20261204/report/high-load-serving/refinement.tar.gz` | 34,338,576 |
| Serving | `work/serving_t4s_20261204/report/recompute-serving/observations.tar.gz` | 186,683,226 |
| Serving | `work/serving_t4s_20261204/report/serving-with-2048/observations.tar.gz` | 36,905,908 |
| Serving | `work/serving_t4s_20261204/report/serving_observations.tar.gz` | 86,898,096 |
| Isolated forward | `work/plain_sol_20261207/order_profiles/order.nsys-rep` | 9,988,103 |
| Isolated forward | `work/plain_sol_20261207/order_profiles/order.sqlite` | 40,771,584 |
| Isolated forward | `work/plain_sol_20261207/profiles/fine-reference.nsys-rep` | 68,448,701 |
| Isolated forward | `work/plain_sol_20261207/profiles/fine-reference.sqlite` | 186,032,128 |
| Isolated forward | `work/plain_sol_20261207/profiles/fine-verbs.t4s.tile.nsys-rep` | 61,600,944 |
| Isolated forward | `work/plain_sol_20261207/profiles/fine-verbs.t4s.tile.sqlite` | 166,338,560 |
| Isolated forward | `work/plain_sol_20261207/profiles/order-reference.nsys-rep` | 72,704,373 |
| Isolated forward | `work/plain_sol_20261207/profiles/order-reference.sqlite` | 196,575,232 |
| Isolated forward | `work/plain_sol_20261207/profiles/order-verbs.t4s.tile.nsys-rep` | 60,473,557 |
| Isolated forward | `work/plain_sol_20261207/profiles/order-verbs.t4s.tile.sqlite` | 162,033,664 |
| Isolated forward | `work/plain_sol_20261207/profiles/reference.nsys-rep` | 41,979,082 |
| Isolated forward | `work/plain_sol_20261207/profiles/reference.sqlite` | 114,212,864 |
| Isolated forward | `work/plain_sol_20261207/profiles/rest-reference.nsys-rep` | 733,130,730 |
| Isolated forward | `work/plain_sol_20261207/profiles/rest-reference.sqlite` | 2,273,509,376 |
| Isolated forward | `work/plain_sol_20261207/profiles/rest-verbs.t4s.tile.nsys-rep` | 551,673,412 |
| Isolated forward | `work/plain_sol_20261207/profiles/rest-verbs.t4s.tile.sqlite` | 1,694,916,608 |
| Isolated forward | `work/plain_sol_20261207/profiles/verbs.t4s.tile.nsys-rep` | 37,834,346 |
| Isolated forward | `work/plain_sol_20261207/profiles/verbs.t4s.tile.sqlite` | 101,617,664 |

The manifest also covers 2,215 individual plain-run observation files for the grid, matched inputs, ideal controls and execution-order tests. Git includes their [exported request, host-call and kernel tables](plain_sol_20261207/study.md) and the [serving results](serving/serving-study.md).

To verify the indexed files on Eos, run the following from the Eos project root, with `manifest` pointing to this checkout’s CSV.

```sh
python3 - "$manifest" <<'PYTHON'
import csv, hashlib, sys
from pathlib import Path
with open(sys.argv[1]) as manifest:
    for row in csv.DictReader(manifest):
        path = Path(row["path_relative_to_eos_project"])
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(4 << 20), b""):
                digest.update(block)
        if path.stat().st_size != int(row["bytes"]) or digest.hexdigest() != row["sha256"]:
            raise SystemExit(f"Capture mismatch: {path}")
PYTHON
```
