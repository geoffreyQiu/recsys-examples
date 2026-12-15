"""Label the actual CPU publications from the two displayed wait-probe replays."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m4k-physical-cta"))
from readiness import draw_publications


def render(run, out):
    records = {
        a: json.loads((run / f"physical-{a}-1.json").read_text()) for a in ("layer", "tile")
    }
    replays = {a: r["trace"][0] for a, r in records.items()}
    publications = {
        a: [(s, t) for layer, s, t in r["cpu"]["ev"] if layer == 0]
        for a, r in replays.items()
    }
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42})
    figure = draw_publications(records, replays, publications, out)
    for extension in ("pdf", "png"):
        figure.savefig(out / f"m-b4-4k-kv-publications.{extension}", dpi=172)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    render(args.run, args.out)
