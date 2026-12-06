"""Compare synthetic Gen-27 and Gen-28 CAD and inspect protected openings offline."""

import argparse
from functools import partial
import os
from pathlib import Path

from . import view26, view27


def render(root, output):
    checks = Path(__file__).resolve().parents[1] / "scripts" / "view28.js"
    view26.export(
        root,
        output,
        partial(view27.example, refined=True),
        "view27.html",
        substitutions={
            "{{CURRENT}}": "28",
            "{{PRIOR}}": "27",
            "{{OPTION}}": '<option value="curved">Refined curved loft</option>',
            "{{PROTECTION}}": '<article><b>Protected sections</b><div class="values" id="protected"></div><small>Each check tracks separate branches or openings that persist at two material thresholds. A replacement must keep every check the previous selection passed.</small></article>',
            "{{RANK}}": "Only eligible alternatives can replace the previous selection. Scores combine predicted overlap and topology evidence, with a small preference for the refined loft. Scores can exceed one.",
            "{{CHECKS}}": "Topology evidence is incomplete or inconsistent.",
            "/*PROTECTION*/": checks.read_text(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    os.umask(0o077)
    render(**vars(parser.parse_args()))
