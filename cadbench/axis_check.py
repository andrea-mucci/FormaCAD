"""Cross-check an editable proposal against unambiguous coordinate labels."""

from copy import deepcopy
from . import general as g, frame
from .hybrid_native import require


def axes(prompt):
    """Return global mention indices only when a clause identifies both axes uniquely."""
    offset = 0
    for words, mentions in g.fragments(prompt):
        parts = [[]]
        for w in words:
            if w in (",", "and"):
                parts.append([])
            else:
                parts[-1].append(w)
        found = {"x": [], "y": []}
        j = 0
        for part in parts:
            n = sum(w in ("@", "#") for w in part)
            terms = set(part)
            if (
                n == 1
                and "@" in terms
                and not terms
                & set(
                    "degrees rotate rotation tilt mirror reflect axis copies diameter radius thickness length width height recess".split()
                )
            ):
                hints = [
                    axis
                    for axis, labels in [
                        ("x", {"x", "left", "right"}),
                        ("y", {"y", "top", "bottom"}),
                    ]
                    if terms & labels
                ]
                if len(hints) == 1:
                    found[hints[0]].append(offset + j)
            j += n
        require(j == len(mentions), "Coordinate alignment changed.")
        if len(found["x"]) == len(found["y"]) == 1:
            yield found["x"][0], found["y"][0]
        offset += j


def check(proposal):
    """Only repair an exact two-way swap of independently defined coordinates."""
    a = deepcopy(proposal)
    p = a["request"]["parameters"]
    b = a["bindings"]
    edits = []
    for ix, iy in axes(a["prompt"]):
        bx, by = b[ix], b[iy]
        if (bx["field"], by["field"]) != ("y", "x"):
            continue
        y, x = bx["parameter"], by["parameter"]
        if not any(f["x"] == x and f["y"] == y for f in a["request"]["features"]):
            continue
        if any(v["parameter"] == x for v in b[:iy]) or any(v["parameter"] == y for v in b[:ix]):
            continue
        p[x], p[y] = p[y], p[x]
        bx.update(parameter=x, field="x")
        by.update(parameter=y, field="y")
        edits.append(
            f"Explicit coordinates assign {bx['source']} to {x} and {by['source']} to {y}."
        )
    if edits:
        try:
            g.u.compile_graph(a["request"])
        except ValueError as exc:
            raise ValueError(
                "Explicit X and Y labels conflict with the proposed geometry. Please restate the coordinates. "
                + str(exc)
            ) from exc
        a["before_axis_check"] = dict(request=proposal["request"], bindings=proposal["bindings"])
        a["repairs"].extend(edits)
        a["questions"].append("Do the corrected X and Y assignments match your intended positions?")
        a["warnings"].append("The score describes the proposal before the coordinate correction.")
    a["axis_changes"] = edits
    a["mode"] = "frame-checked" if a["encoder"] == "transformer" else "frame-cnn-checked"
    return a


class Checked:
    def __init__(self, path=frame.WEIGHTS):
        self.model = frame.load(path)
        self.kind = self.model.kind

    def inspect(self, prompt):
        return check(self.model.inspect(prompt))
