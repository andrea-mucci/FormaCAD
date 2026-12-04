"""Development checks for the linked example, including unsupported changes to its meaning."""

import json

from . import example8, gen8, wording8
from .unified_geometry import oracle

# These mutations informed the release guards. Keep them separate from the frozen probes.
BLOCK = [
    ("10 mm", "10 ± 1 mm"),
    ("10 mm", "10 mil"),
    ("10 mm", "10 mm radius"),
    ("10 mm", "10 mm square"),
    ("same as the first", "independent of the first"),
    ("same as the first", "twice the first"),
    ("12.", "12. Add a groove."),
    ("12.", "12. Also add a hole."),
    ("12.", "12. Round all corners."),
    ("12.", "12. Leave out the window."),
    ("12.", "12. Make it a triangle."),
    ("12.", "12. Mirror the window."),
]


def run(parser=None):
    from .wording7 import reference

    target = reference([("hole", -32, 6, 10), ("rectangle", 26, "f1_y", 18, 12)])
    target["parameters"].update(width=124, depth=72, thickness=9)
    opposite = target | dict(relations=dict(f2_y=dict(source="f1_y", scale=-1, offset=0)))
    cases = [(example8.PART, target), (example8.PART.replace("same as", "opposite of"), opposite)]
    for old, new in BLOCK:
        assert example8.PART.count(old) == 1
        cases.append((example8.PART.replace(old, new), None))
    if parser is None:
        parser = gen8.load()
    rows = []
    for text, req in cases:
        edit = wording8.edits(req) if req else None
        refs = [oracle(req, e) for e in ({}, edit)] if req else None
        rows.append(
            dict(text=text, request=req, result=wording8.score(parser, text, req, edit, refs))
        )
    return dict(passed=sum(r["result"]["ok"] for r in rows), n=len(rows), rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
