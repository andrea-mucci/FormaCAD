"""Controlled choices written after freezing the model. The same author designed the classifier."""

from functools import cache
from hashlib import sha256
import json

from . import ask6, policy5, search4

# A missing reference means the wording should leave both options open.
CASES = [
    ("slot_x", "slot_y", "slot_x", "Machine an oblong opening running left to right"),
    ("slot_x", "slot_y", "slot_y", "I need the long direction of the slot parallel to Y"),
    ("slot_x", "slot_y", "slot_x", "Use the X direction for the long side of the slot"),
    ("slot_x", "slot_y", "slot_y", "Put in a slot running up the page"),
    ("slot_x", "slot_y", "slot_y", "I need a vertical slot"),
    ("slot_x", "slot_y", "slot_x", "Let the slot run horizontally"),
    ("slot_x", "slot_y", None, "Slot direction is still unknown"),
    ("slot_x", "slot_y", None, "The slot may be horizontal or vertical"),
    ("slot_x", "slot_y", None, "Place a slot near the horizontal edge"),
    ("slot_x", "slot_y", None, "Tentatively use a horizontal slot"),
    ("slot_x", "slot_y", None, "Put a slot in the plate"),
    ("slot_x", "slot_y", None, "In the horizontal view show a slot of unspecified direction"),
    ("x", "y", "x", "Reflect a hole across the vertical centre line"),
    ("x", "both", "both", "Make the same hole in all four quadrants"),
    ("y", "both", "y", "Use a pair of holes mirrored above and below the horizontal axis"),
    ("none", "x", "none", "Drill this hole only once"),
    ("y", "x", "y", "Copy the hole by negating its Y coordinate"),
    ("both", "none", "both", "Reflect the hole about both centerlines"),
    ("x", "y", None, "Add the reflected hole, axis undecided"),
    ("x", "both", None, "Copy a hole, possibly in all four quadrants"),
    ("x", "none", None, "I might want a single hole"),
    ("x", "y", None, "Mirror this hole on a centerline"),
    ("none", "both", None, "One hole or four quadrants"),
    ("x", "y", None, "Mirror the hole across the X axis, direction tentative"),
]


def candidate(value):
    p = dict(width=128, depth=91, thickness=7, f1_x=26, f1_y=18)
    f = dict(x="f1_x", y="f1_y", x_from="center", y_from="center")
    if value.startswith("slot"):
        f.update(kind=value, mirror="none", length="f1_length", width="f1_width")
        p.update(f1_length=21, f1_width=7)
    else:
        f.update(kind="hole", mirror=value, diameter="f1_diameter")
        p.update(f1_diameter=8)
    return dict(
        request=dict(parameters=p, features=[f], edits=[]),
        bindings=[dict(parameter=k, source=f"{v} mm") for k, v in p.items()],
        questions=["Check dimensions."],
        warnings=[],
        source=value,
    )


@cache
def pair(left, right):
    # Generate the two actual solids once per order. Selection does not inspect wording.
    return search4.select([candidate(left), candidate(right)], 2, [], "")


def run():
    rows = []
    for left, right, target, phrase in CASES:
        sizes = "length 21 mm and width 7 mm" if left.startswith("slot") else "diameter 8 mm"
        prompt = f"Plate 128 mm by 91 mm by 7 mm. {phrase}, centered at X 26 mm, Y 18 mm, {sizes}."
        for first, second in [(left, right), (right, left)]:
            proposal = pair(first, second)
            if proposal["source"] != first:
                raise ValueError("Unexpected geometry reorder")
            old = policy5.apply(prompt, proposal)
            new = ask6.apply(prompt, old)
            rows.append(
                dict(
                    prompt=prompt,
                    target=target,
                    default=first,
                    other=second,
                    gen5=bool(old["clarification"]),
                    gen6=bool(new["clarification"]),
                    learned=new["policy"]["learned"],
                )
            )
    summary = {}
    for m in ["gen5", "gen6"]:
        summary[m] = dict(
            correct_direct=sum(not r[m] and r["target"] == r["default"] for r in rows),
            unsafe_direct=sum(not r[m] and r["target"] != r["default"] for r in rows),
            ambiguous_asked=sum(r[m] and r["target"] is None for r in rows),
            wrong_default_asked=sum(
                r[m] and r["target"] is not None and r["target"] != r["default"] for r in rows
            ),
        )
    return dict(
        weights_sha256=sha256(ask6.WEIGHTS.read_bytes()).hexdigest(),
        cases_sha256=sha256(json.dumps(CASES).encode()).hexdigest(),
        summary=summary,
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
