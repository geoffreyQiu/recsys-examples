"""Check the plain-run release without GPUs or optional plotting libraries."""
import argparse
import ast
import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
BATCHES = {1, 2, 4, 8, 16, 32}


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def verify_c256():
    base = ROOT / "results/bf16/c256"
    keys = lambda data: {(r["model"], int(r["B"]), int(r["L"])) for r in data}
    cells = rows(base / "paired/cells.csv")
    causes = rows(base / "paired/root_causes.csv")
    assert len(cells) == len(causes) == len(keys(cells)) == 282
    assert keys(cells) == keys(causes)
    coarse = [r for r in cells if r["published_class"]]
    assert len(coarse) == 214
    assert sum(float(r["wire_floor_us"]) > float(r["recompute_us"]) for r in coarse) == 136
    comparison = rows(base / "transport/transport-comparison.csv")
    assert {(r["model"], int(r["batch_users"]), int(r["history_tokens_per_user"]))
            for r in comparison} == keys(coarse)
    for model, expected in (("S", 48), ("M", 39), ("L", 55)):
        modes = []
        for mode in ("verbs.t4s.tile", "recompute"):
            paths = list((base / "roofline/data").glob(f"{model}-{mode}-*.jsonl"))
            assert len(paths) == 1
            recs = [json.loads(s) for s in paths[0].read_text().splitlines()]
            assert len(recs) == expected * len(BATCHES)
            shapes = {(int(r["B"]), int(r["L"])) for r in recs}
            assert len(shapes) == len(recs) and {b for b, h in shapes} == BATCHES
            assert all(r["host_mean_ms"] > 0 and not r.get("check_bad_words") for r in recs)
            modes.append(shapes)
        assert modes[0] == modes[1]
    print("C256 verified: 214 feasible coarse comparisons, 282 paired causes and 852 dense shape pairs")


def verify_files():
    errors = []
    count = 0
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if any(d in {".git", "__pycache__", "build", "outputs"} for d in rel.parts):
            continue
        if path.suffix == ".py":
            try:
                ast.parse(path.read_bytes(), filename=str(rel))
            except SyntaxError as exc:
                errors.append(f"{rel}: {exc}")
        if not path.is_file() or path.suffix != ".md":
            continue
        markdown = re.sub(r"^`{3,}.*?^`{3,}[^\n]*", "", path.read_text(), flags=re.M | re.S)
        for dest in re.findall(r'\]\(\s*(<[^>\n]+>|[^)\s]+)\s*\)', markdown):
            dest = dest.strip("<>")
            parsed = urlsplit(dest)
            if parsed.scheme in {"https", "http", "mailto"} or not parsed.path:
                continue
            count += 1
            target = (path.parent / unquote(parsed.path)).resolve()
            if not target.is_relative_to(ROOT) or not target.exists():
                errors.append(f"{rel}: {dest}")
    if errors:
        raise SystemExit("Invalid source or local reference\n" + "\n".join(errors))
    print(f"Python sources and {count} local Markdown references verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--links-only", action="store_true")
    args = parser.parse_args()
    verify_files()
    if not args.links_only:
        verify_c256()
        subprocess.run([sys.executable, str(ROOT / "tools/plain_results/verify.py"),
                        str(ROOT / "results")], check=True)
