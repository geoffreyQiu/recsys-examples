"""Reconstruct the six BF16 figures and modeled curves from published isolated observations."""
import argparse
import csv
from pathlib import Path
import sys

from pypdf import PdfReader, PdfWriter

from grid_spec import MODEL_HISTORIES, TILE, test_histories
import matrices
import roofline


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def draw(release, out, candidates):
    project = Path(__file__).resolve().parents[3]
    sys.path.extend([str(project / "tools"), str(project / "tools" / "roofline")])
    import sol
    import batch4

    out.mkdir(parents=True, exist_ok=True)
    matrix = read(release / "matrix.csv")
    numeric = {"ratio", "tile_ratio", "displayed_delta_pct", "raw_delta_pct"}
    for row in matrix:
        row.update({key: float(row[key]) for key in numeric})
        row.update({key: int(row[key]) for key in ("B", "H")})
    crosses = read(release / "crossings.csv")
    for row in crosses:
        if row["B"]:
            row["B"] = int(row["B"])
        row["tokens"] = float(row["tokens"]) if row["tokens"] else None
    matrices.render(out, matrix, crosses, candidates)
    observations = read(release / "observations.csv")
    stems = [f"c{candidates}-{kind}" for kind in ("breakeven", "causes", "fastest")]
    for model in "SML":
        records = [r for r in observations if r["model"] == model]
        obs = {}
        for r in records:
            if r["mode"] in (TILE, "recompute"):
                arm = "fetch" if r["mode"] == TILE else "recompute"
                obs[int(r["B"]), int(r["H"]), arm] = (
                    float(r["mean_ms"]), int(r["samples"]), float(r["sd_ms"]), int(r["publication_rows"]))
        tiles = 128 if model == "S" else 64
        rows = roofline.model_rows(model, sol, obs, tiles, candidates)
        sensitivity = roofline.bandwidth_rows(model, rows, sol, candidates)
        jobs = ",".join(sorted({r["job"] for r in records}))
        caption = (f"{len(test_histories(model))} measured histories per batch   ·   "
                   f"{len(MODEL_HISTORIES)} modeled histories per batch   ·   H100 SXM + CX-7   ·   Slurm {jobs}")
        stem = f"{model.lower()}-c{candidates}-roofline"
        roofline.render(out, model, stem, rows, sensitivity, sol, batch4, caption, tiles, candidates)
        roofline.table(out / f"{stem}.csv", rows)
        roofline.table(out / f"{stem}-bandwidth.csv", sensitivity)
        stems.append(stem)
    with PdfWriter() as writer:
        for stem in stems:
            writer.add_page(PdfReader(out / f"{stem}.pdf").pages[0])
        writer.write(str(out / f"plain-c{candidates}.pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=int, choices=(1024, 2048))
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    draw(options.release, options.output, options.candidates)
