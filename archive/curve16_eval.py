"""Compare synthetic arch prompts, standalone CadQuery programs and reopened FreeCAD solids."""

import argparse
import json
from pathlib import Path
from random import Random
import runpy

from . import affine, curve16 as c, design
from .fixtures import write_json
from .hybrid_native import require


def cases():
    rng = Random(1603)
    for i in range(8):
        p = dict(
            span=48 + 2 * i, rise=47 + i, wall=3 + i % 3, width=15 + i, foot=18 + i, base=5, bore=6
        )
        if i % 2:
            p["radius"] = 12 + i
        fields = [f"{rng.choice(c.NAMES[k])} {v} mm" for k, v in p.items()]
        rng.shuffle(fields)
        prompt = rng.choice(
            ["Arch support, ", "Build an arched bracket with ", "Curved support: "]
        ) + ", ".join(fields)
        q = c.predict(prompt)
        require(q["parameters"] == p, "Reordered dimensions changed.")
        # Explicitly supplied structured relationships exercise persistence separately.
        if i % 4 >= 2:
            del p["base"], p["foot"]
            q["parameters"] = p
            q["relations"] = dict(
                base=dict(source="wall", scale=1, offset=2),
                foot=dict(
                    terms=[dict(source="base", scale=2), dict(source="bore", scale=1)], offset=2
                ),
            )
        q["edits"] = [{k: v + 1} for k, v in p.items()] + [
            dict(span=p["span"] + 4, rise=p["rise"] + 2)
        ]
        yield prompt, q


def evaluate(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (prompt, q) in enumerate(cases()):
        out = root / f"support-{i + 1}"
        result = c.export(q, out)
        (out / "review.html").write_text(c.review_html(q))
        # Only this benchmark's own generated, synthetic source is loaded.
        program = runpy.run_path(str(out / "part.py"))
        for edit, probe in zip([{}, *q["edits"]], result["checks"], strict=True):
            p = affine.expand_parameters(q, edit)
            shape = program["make"](program["p"] | edit) if edit else program["result"]
            c.verify(p, shape)
            require(
                design.compare_shapes(shape, c.build(p))["ok"],
                "Standalone source changed geometry.",
            )
        rows.append(
            dict(
                prompt=prompt,
                profile="bridge" if "radius" in q["parameters"] else "semicircle",
                linked_fields=len(q.get("relations", {})),
                edits_passed=len(q["edits"]),
                maximum_relative_difference=max(v["relative_difference"] for v in result["checks"]),
            )
        )
    return dict(
        scope="Synthetic development prompts. Links are supplied after parsing. Each state checks analytic dimensions, CadQuery, reopened FreeCAD and STEP.",
        freecad=result["freecad"],
        occt=result["occt"],
        initial_passed=len(rows),
        edits_passed=sum(r["edits_passed"] for r in rows),
        rows=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    report = evaluate(args.output)
    write_json(args.output / "curves.json", report)
    print(json.dumps(report, indent=2))
