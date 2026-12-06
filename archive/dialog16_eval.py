"""Exercise multi-turn edits and check the resulting dimensions, focus and rollback."""

import argparse
import json
from pathlib import Path
from . import affine, curve16, dialog16 as d, gen16
from .hybrid_native import require


def run():
    parser = gen16.load()
    totals = dict(conversations=0, turns=0, applied=0, ask=0, refused=0, undo=0, redo=0)
    for i in range(4):
        plate = f"""Make a plate
width = {152 + i} mm
depth = 80 mm
thickness = 10 mm
Place two round holes
diameter = {5 + i} mm
x = -45 mm
y = -12 mm
Second hole
x = 45 mm
y = 12 mm
Cut a rectangular window
length = 25 mm
width = 13 mm
x = 0 mm
y = match the round hole"""
        for prompt in [plate, curve16.EXAMPLE.replace("48 mm", f"{48 + i} mm")]:
            s = d.start(parser.inspect(prompt))
            totals["conversations"] += 1

            def step(text, status="applied", **expected):
                nonlocal s
                old = s
                s = d.turn(s, text)
                require(s["status"] == status, f"Unexpected result for {text}")
                if status in ("refused", "ask"):
                    require(s["current"] == old["current"], "Incomplete edit mutated the design.")
                values = affine.expand_parameters(s["current"]["request"])
                require(all(values[k] == v for k, v in expected.items()), "Wrong edited value.")
                totals["turns"] += 1
                totals[status] += 1

            if prompt == plate:
                for _ in range(2):
                    key = d.choices(s)[0]["key"]
                    step({"f2_diameter": "yes", "f3_y": "use the first hole"}[key])
                step("move the first hole up by 4 mm", f1_y=-8, f3_y=-8)
                step("increase diameter by 1 mm", "ask")
                step("first hole", f2_diameter=6 + i)
                step("set f2_diameter to 3 mm", "refused")
                step(
                    "unlink f2_diameter and increase it by 1 mm",
                    f1_diameter=6 + i,
                    f2_diameter=7 + i,
                )
                step("undo", "undo", f2_diameter=6 + i)
                step("redo", "redo", f2_diameter=7 + i)
            else:
                step("use a flat bridge with radius 14 mm", radius=14)
                step("decrease it by 2 mm", radius=12)
                step("link base to half wall plus 2 mm", base=4)
                step("increase wall by 2 mm", wall=6, base=5)
                step("set bore to 30 mm", "refused")
                step("use a semicircle")
                step("undo", "undo", radius=12)
                step("redo", "redo")
                require("radius" not in d.reviewed(s)["parameters"], "Profile change lost.")
            require(d.reviewed(d.replay(s)) == d.reviewed(s), "Replay mismatch.")
    return dict(
        scope="Scripted development conversations with known answers, including ambiguity and invalid edits.",
        **totals,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    result = json.dumps(run(), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")
