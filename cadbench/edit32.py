"""Edit region heights, individual layers and visual hull dimensions with one-step undo."""

import argparse
import copy
import json
import os
from pathlib import Path
import re
from . import edit31, generate32, region32, hull32
from .organic16_mesh import check


def propose(recipe, text, previous=None):
    command = " ".join(text.lower().strip().rstrip(".!?").split())
    schema = recipe.get("schema")
    if command in ("undo", "undo that") or schema not in (region32.SCHEMA, hull32.SCHEMA):
        return edit31.propose(recipe, text, previous)
    m = re.fullmatch(
        r"(increase|decrease) (?:the )?(height|layer [1-9]|[xyz]) by ([0-9]{1,2}(?:[.][0-9]{1,2})?)%",
        command,
    )
    check(m, "specify a dimension and percentage")
    direction, target, amount = m.groups()
    check(0 < float(amount) <= 50, "choose a change above zero and at most 50%")
    factor = 1 + float(amount) * (1 if direction == "increase" else -1) / 100
    revised = copy.deepcopy(recipe)
    if schema == hull32.SCHEMA:
        check(target in ("x", "y", "z"), "choose x, y or z")
        revised["scale"]["xyz".index(target)] *= factor
    elif target == "height":
        return region32.scaled(recipe, factor)
    else:
        check(target.startswith("layer "), "choose height or a numbered layer")
        i = int(target.split()[1])
        levels = revised["levels_mm"]
        check(i < len(levels), "unknown layer")
        delta = (levels[i] - levels[i - 1]) * (factor - 1)
        levels[i:] = [v + delta for v in levels[i:]]
        region32.local(revised)
    return revised


def edit(source, instruction, output):
    return edit31.edit(
        source, instruction, output, propose_fn=propose, rebuild_fn=generate32.rebuild
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("instruction")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(edit(args.source, args.instruction, args.output), indent=2))
