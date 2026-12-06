"""Reject graph interpretations that contradict explicit dimensions, anchors or operations."""

import re
from . import general as g, gen3
from .hybrid_native import require

EDGE = r"left|right|top|bottom|center|centre"
CHOICE = re.compile(
    rf"\b(?:either\s+)?(?:the\s+)?({EDGE})(?:\s+(?:edge|side))?\s+or\s+(?:the\s+)?({EDGE})(?:\s+(?:edge|side))?\b",
    re.I,
)


def choices(text):
    matches = list(CHOICE.finditer(text))
    if not matches:
        return None
    require(len(matches) == 1, "Specify one reference choice at a time.")
    m = matches[0]

    def replace(edge):
        edge = edge.lower().replace("centre", "center")
        return "the " + edge + (" edge" if edge != "center" else "")

    # Keep "from the" grammatical, including when the first alternative lacks an article.
    return [(v, text[: m.start()] + replace(v) + text[m.end() :]) for v in m.groups()]


BEFORE = re.compile(
    r"\b(?:(center|local|left|right|top|bottom)\s+)?(x|y|left|right|top|bottom|thickness|width|length|height|recess depth|pocket depth|cut depth|recess|diameter|depth)(?:\s+(?:coordinate|position|offset|inset|distance|edge|value))?\s*(?:(?:of|is|at|=|:)\s*)?$"
)
AFTER = re.compile(
    r"^\s*(?:(?:in|inward|away)\s+)?(?:from|off)\s+(?:the\s+)?(left|right|top|bottom|center)\b"
)
AXIS = {"left": "x", "right": "x", "top": "y", "bottom": "y"}
ROLES = {
    "diameter": {"diameter", "mouth", "bore"},
    "depth": {"depth", "recess"},
    "width": {"width", "diameter", "side"},
    "height": {"height", "thickness"},
    "length": {"length", "width", "depth", "side"},
}


def check(body, a):
    text = gen3.normalize(body).lower().replace("centre", "center")
    visible = g.COPY.sub(lambda m: " " * len(m[0]), g.u.ANGLE.sub(lambda m: " " * len(m[0]), text))
    matches = list(g.MARK.finditer(visible))
    bindings = a["bindings"]
    require(
        len(matches) == len(bindings),
        "The number of measurements changed. Confirm each dimension and unit.",
    )
    features = a["request"]["features"]
    for i, (m, b) in enumerate(zip(matches, bindings, strict=True)):
        if m[1] is None:
            continue
        left = text[matches[i - 1].end() if i else 0 : m.start()]
        right = text[m.end() : matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        before = BEFORE.search(left)
        # Orientation words and mirror directions are not measurement labels.
        if (
            before
            and re.search(
                r"\b(?:along|about|parallel to|oriented|flat|to|and)\s+$", left[: before.start()]
            )
            and before[2] in (*AXIS, "x", "y")
            and not before[1]
            and not re.search(r"\b(?:inset|edge|coordinate|offset)\b", before[0])
        ):
            before = None
        after = AFTER.match(right)
        field = b["field"]
        anchor = None
        if before:
            prefix, label = before.groups()
            if label in AXIS:
                anchor = label
                label = AXIS[label]
            elif label in ("x", "y"):
                anchor = "center" if prefix == "local" else prefix
            if label in ("pocket depth", "cut depth", "recess depth"):
                label = "recess"
            require(
                field in ROLES.get(label, {label}),
                f"The proposed {field} contradicts the written {label} at {m[0]}. Check the measurement roles.",
            )
        if after and not (
            field in ("height", "recess", "thickness") and after[1] in ("top", "bottom")
        ):
            anchor = after[1]
        post = re.match(r"\s+(?:on|along) (?:the )?([xy])(?:\s+axis)?(?:[,.;]|$)", right)
        if post:
            require(field == post[1], "Check the explicitly named coordinate axis.")
        if anchor and (anchor in AXIS or field in ("x", "y")):
            require(
                field in ("x", "y") and AXIS.get(anchor, field) == field,
                "The stated reference and axis disagree.",
            )
            owners = [f for f in features if str(f[field]).lstrip("-") == b["parameter"]]
            require(
                any(f[field + "_from"] == anchor for f in owners),
                f"The {field.upper()} coordinate must use the stated {anchor} reference. Check placement and clearance.",
            )
    kinds = [f["kind"] for f in features]
    for pattern, allowed in [
        (r"\bblind (?:round |circular )?pocket\b", {"pocket", "boss_pocket", "recessed_boss"}),
        (
            r"(?<!square )(?<!rectangular )\bthrough hole\b",
            {
                "hole",
                "boss_hole",
                "bored_boss",
                "counterbore",
                "countersink",
                "compound",
                "tilted_x",
                "tilted_y",
            },
        ),
        (r"\bhorizontal (?:through )?slot\b", {"slot_x"}),
        (r"\bvertical (?:through )?slot\b", {"slot_y"}),
        (r"\bcounterbore(?:d)?\b", {"counterbore"}),
        (r"\bcountersink\b|\bcountersunk\b", {"countersink"}),
    ]:
        if re.search(pattern, text):
            require(
                bool(set(kinds) & allowed),
                "The proposal changes an explicit operation. Check the requested dimensions and clearances.",
            )


# A labelled stepped opening cannot be repaired by exchanging its diameters.
# Apply only when the two dimensions belong to one unambiguous instruction.
BORE_SIZE = re.compile(
    rf"\b(through|thru|pilot|mouth|opening|outer|head)\s+(?:hole\s+)?(?:diameter|dia\.?)\s*(?:of|is|=|:)?\s*({gen3.NUM})\s*(mm|cm|inches|inch|in)\b",
    re.I,
)


def check_bore(prompt):
    from decimal import Decimal
    from . import gen

    for sentence in gen.SENTENCE.split(prompt):
        if (
            len(re.findall(r"\b(?:counterbore[ds]?|countersink[s]?|countersunk)\b", sentence, re.I))
            != 1
        ):
            continue
        sizes = {"through": [], "mouth": []}
        for role, n, unit in BORE_SIZE.findall(sentence.lower()):
            field = "through" if role in ("through", "thru", "pilot") else "mouth"
            sizes[field].append(Decimal(n) * Decimal({"mm": "1", "cm": "10"}.get(unit, "25.4")))
        if len(sizes["through"]) == len(sizes["mouth"]) == 1:
            through, mouth = sizes["through"][0], sizes["mouth"][0]
            require(
                0 < through < mouth,
                f"The stated mouth ({mouth} mm) must be wider than the through hole ({through} mm). Which diameter should change?",
            )
