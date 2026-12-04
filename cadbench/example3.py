"""Build a fully learned example and export the verified request with five edit probes."""

import argparse
from pathlib import Path
from . import cad_request, constraints2, gen2, gen3, unified_geometry
from .hybrid_native import require


def example():
    case = next(constraints2.cases())
    body = case["body"].rstrip(".").replace(". ", ", then ")
    commands = [
        "Keep feature 3 x halfway between feature 1 x and feature 2 x.",
        *case["commands"][1:],
    ]
    return body + ". " + " ".join(c.rstrip(".") + "." for c in commands), case["target"]


def build(root):
    prompt, target = example()
    proposal = gen3.load(strict=True).inspect(prompt)
    require(
        gen2.replay(proposal) == proposal["request"] == target | dict(edits=[]),
        "Unexpected example prediction",
    )
    require(
        all(x["method"] == "formula3" for x in proposal["generated"]), "Expected neural constraints"
    )
    cad_request.review(proposal, root / "example")
    require(unified_geometry.export(target, root / "demo")["ok"], "Export failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    build(p.parse_args().output)
