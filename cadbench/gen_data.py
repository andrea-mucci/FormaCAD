"""Generate typed relationship programs and split by language template family."""

import hashlib
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen"
ORDINAL = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth".split()
SELECTORS = "leftmost rightmost tallest shortest widest narrowest earliest latest".split()
FIELDS = {
    "diameter": "diameter|outside diameter|diameter|diameter|diameter",
    "height": "height|boss height|height",
    "recess": "recess|depth|recess depth|pocket depth|cut depth|recess",
    "x": "x|x offset|x coordinate",
    "y": "y|y offset|y coordinate",
    "bore": "bore|bore diameter",
    "mouth": "mouth|mouth diameter",
    "length": "length|slot length",
    "width": "width|slot width",
    "side": "side|side length",
    "angle": "angle|rotation angle",
    "tilt": "tilt|tilt angle",
}
PLATE = dict(thickness="thickness|thickness|stock thickness", width="width", depth="depth")
# Each selector combines a measure with a direction. Hold back complete
# sentence frames while sharing comparative words across training examples.
NOUN = "boss|boss|boss|round boss|cylindrical boss|raised boss|post|pad|protrusion"
MAX = "greatest|maximum|largest|highest|biggest|most|larger|greater|higher|biggest overall"
MIN = "least|minimum|smallest|lowest|shortest|lesser|smaller|lower|least overall"
AXES = [
    (
        "x coordinate|x value|x position|horizontal coordinate|x location|x offset|center x|center x coordinate",
        "leftmost",
        "rightmost",
    ),
    (
        "height|height|height above the plate|top|top face|top surface|elevation|vertical extent|rise|projection above the base|z coordinate",
        "shortest",
        "tallest",
    ),
    (
        "diameter|outside diameter|outer diameter|width|radius|cross section|diameter|span|distance across|footprint|circumference",
        "narrowest",
        "widest",
    ),
    (
        "feature number|index|operation number|sequence number|position in the build order",
        "earliest",
        "latest",
    ),
]
ACTION = "made|added|created|specified|introduced|put in|modeled|modelled|described|mentioned|listed|built|drawn|defined|placed|requested|extruded|inserted|generated"
PHRASES = {
    "leftmost": "leftmost|left most|left hand|left|far left|extreme left|furthest left|farthest left|furthest to the left|farthest to the left|at the left end|toward negative x|closest to the left edge|on the left side|with the most negative x|at the far left|nearest the left edge",
    "rightmost": "rightmost|right most|right hand|right|far right|extreme right|furthest right|farthest right|furthest to the right|farthest to the right|at the right end|toward positive x|closest to the right edge|on the right side|with the most positive x|at the far right|nearest the right edge",
    "tallest": "tallest|taller|highest|higher|highest up|standing tallest|rising highest|rising the most|sticking up most|projecting highest|projecting the most|extending highest|most elevated|standing highest above the base|extending furthest above the surface",
    "shortest": "shortest|shorter|lowest|lower|least tall|lowest down|standing lowest|rising least|rising the least|sticking up least|projecting lowest|projecting the least|extending lowest|least elevated|standing lowest above the base|extending least above the surface",
    "widest": "widest|wider|broadest|broader|thickest|thicker|largest across|largest in diameter|biggest around|fattest|widest across its face|largest by diameter",
    "narrowest": "narrowest|narrower|slimmest|slimmer|thinnest|thinner|smallest across|smallest in diameter|smallest around|skinniest|narrowest across its face|smallest by diameter",
    "earliest": "earliest|first|earlier|older|oldest|initial|original|first in the sequence|before the others|at the beginning|first in order|first in the feature tree|before any other|before the rest|at the start",
    "latest": "latest|last|later|newer|newest|final|most recent|last in the sequence|after the others|at the end|last in order|last in the feature tree|after every other|after the rest|most recently",
}


def pick(r, s):
    return r.choice(s.split("|"))


def selector(r, split):
    k = r.choice(SELECTORS)
    i = SELECTORS.index(k)
    axis = pick(r, AXES[i // 2][0])
    level = pick(r, MAX if AXES[i // 2][2] == k else MIN)
    noun = pick(r, NOUN)
    adj = pick(r, PHRASES[k])
    if i >= 6 and r.random() < 0.62:
        verb = pick(r, ACTION)
        adv = pick(
            r,
            "first|earliest|before the others|before any other|at the start|originally"
            if i == 6
            else "last|latest|after the others|after all the rest|at the end|most recently",
        )
        adj = pick(r, f"{verb} {adv}|{adv} {verb}|I {verb} {adv}|you {verb} {adv}|we {verb} {adv}")
    if i in (2, 3) and r.random() < 0.37:
        verb = pick(r, "rises|stands|extends|projects|sticks out|protrudes|reaches|sits")
        adv = pick(
            r,
            "highest|the most|the highest|furthest|most"
            if i == 2
            else "lowest|the least|least|the lowest",
        )
        adj = f"{verb} {adv} " + pick(
            r, "|above the base|over the plate|above the surface|from the plate"
        )
    if i in (0, 1) and r.random() < 0.36:
        adj = (
            pick(r, "furthest|farthest|most|extreme")
            + " "
            + pick(r, "along|toward|in the direction of")
            + " "
            + ("negative x" if i == 0 else "positive x")
        )
    if split == "train":
        by = pick(
            r,
            f"with the {level} {axis}|having the {level} {axis}|whose {axis} is {level}|whose {axis} is the {level}|that has the {level} {axis}|showing the {level} {axis}|with {level} {axis}|whose center has the {level} {axis}",
        )
        attr = pick(
            r,
            f"{adj} {noun}|{adj} {noun}|{noun} {adj}|{noun} that is {adj}|{noun} that {adj}|{noun} which is {adj}|{noun} which was {adj}|{noun} {adj} of all|{noun} located {adj}|{noun} positioned {adj}|{noun} sitting {adj}",
        )
        if r.random() < 0.035:
            return k + " boss", ["select", k]
    elif split == "validation":
        by = f"whose measured {axis} has the {level} value"
        attr = f"{noun} identified as {adj} among these"
    else:
        by = f"for which the {axis} comes out {level}"
        attr = f"{noun} I would describe as {adj} in this design"
    return pick(r, "the |the |that |") + (noun + " " + by if r.random() < 0.48 else attr), [
        "select",
        k,
    ]


def identifier(r, i):
    return pick(
        r,
        f"feature {i}|feature {i}|feature number {i}|feature #{i}|the {ORDINAL[i - 1]} feature|operation {i}|the {ORDINAL[i - 1]} operation",
    )


def name(r, ident, field):
    return pick(
        r,
        f"{ident} {field}|{ident}'s {field}|the {field} of {ident}|{field} on {ident}|the {field} for {ident}|{field} of {ident}",
    )


def link(r, split):
    n = r.randint(2, 16)
    field = r.choice(list(FIELDS) + ["diameter"] * 4 + ["recess"] * 3 + ["height"] * 2)
    target = name(r, identifier(r, n), pick(r, FIELDS[field]))
    origin = pick(r, "ref1|ref1|ref1|parent|parent|plate")
    options = PLATE if origin == "plate" else FIELDS
    src = r.choice(
        list(options)
        + (["diameter"] * 3 + ["height"] * 3 if origin != "plate" else ["thickness"] * 2)
    )
    if field in ("angle", "tilt"):
        origin = "ref1"
        src = r.choice(("angle", "tilt"))
        options = FIELDS
    elif src in ("angle", "tilt"):
        src = "height"
    if field in options and r.random() < 0.38:
        src = field
    if origin == "parent" and src not in ("height", "diameter", "x", "y"):
        src = r.choice(("height", "diameter"))
    ident = {
        "ref1": identifier(r, r.randint(1, n - 1)),
        "parent": pick(r, "parent|its parent|the parent|the parent boss|its supporting boss"),
        "plate": pick(r, "plate|the plate|stock|the base plate"),
    }[origin]
    expr = name(r, ident, pick(r, options[src]))
    scale = pick(r, "one|one|one|one|half|half|double|quarter|triple|scalar|scalar")
    if scale == "scalar":
        factor = pick(r, "0.6|1.25|3/4|0.75|1.5|2.5|0.35|1/3")
        expr = pick(
            r,
            f"{factor} times {expr}|{factor} * {expr}|{expr} times {factor}|{expr} multiplied by {factor}",
        )
    elif scale != "one":
        prefix = pick(
            r,
            {
                "half": "half|half of|one half of",
                "double": "double|twice|two times",
                "quarter": "one quarter of|a quarter of|quarter of",
                "triple": "triple|three times",
            }[scale],
        )
        expr = f"{prefix} {expr}"
    sign = pick(r, "zero|zero|zero|add|subtract")
    if field in ("angle", "tilt"):
        sign = "zero"
    if sign != "zero":
        amount = pick(r, "1 mm|2 mm|3.5 mm|0.2 cm|0.1 in|5 mm")
        op = pick(r, "plus|+|increased by" if sign == "add" else "minus|-|decreased by|less")
        comp = pick(
            r,
            "larger|bigger|more|greater|higher|wider|longer|deeper|above"
            if sign == "add"
            else "smaller|less|lower|narrower|shorter|shallower|below",
        )
        expr = pick(r, f"{expr} {op} {amount}|{expr} {op} {amount}|{amount} {comp} than {expr}")
    if split == "train":
        pattern = pick(
            r,
            "link T to S|set T to S|make T S|make T match S|keep T S|T should equal S|T equals S|use S for T|drive T from S|bind T to S|set T equal to S|make T equal S|T must be S|T = S|match T to S|make T the same as S|tie T to S|let T be S|keep T equal to S",
        )
    elif split == "validation":
        pattern = "ensure T remains equal to S"
    else:
        pattern = "I need T to track S"
    ref = "ref0" if pattern.index("T") < pattern.index("S") or origin != "ref1" else "ref1"
    source = "ref0" if ref == "ref1" else origin
    return pattern.replace("T", target).replace("S", expr), [
        "bind",
        ref,
        field,
        source,
        src,
        scale,
        sign,
    ]


def negative(r, kind):
    if kind == "selector":
        a = pick(r, "highest|widest|earliest|shortest|leftmost")
        b = pick(r, "lowest|latest|rightmost|narrowest")
        return pick(
            r,
            f"the {a} or {b} boss|not the {a} boss|any boss except the {b} one|the {a} and {b} boss|a boss|one of the bosses|the other boss|the middle boss|the nearest boss|the bigger boss|the second tallest boss|a random boss|the boss with a diameter|the next boss|the boss",
        ), ["reject"]
    text, _ = link(r, "train")
    return pick(
        r,
        f"do not {text}|maybe {text}|{text} or another dimension|{text} except for the first feature|{text} if possible|keep dimensions independent|set the diameter|link the features together",
    ), ["reject"]


def fingerprint(text):
    s = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    s = re.sub(r"^(the|a) ", "", s)
    return hashlib.sha256(s.encode()).hexdigest()


def data(split):
    count = {"train": 14000, "validation": 600, "test": 600}[split]
    deny = set((OUT / "exclude.txt").read_text().splitlines())
    for earlier in {"train": (), "validation": ("train",), "test": ("train", "validation")}[split]:
        deny.update(fingerprint(r["text"]) for r in data(earlier))
    seen = set()
    r = random.Random("gen-v1-" + split)
    while len(seen) < count:
        kind = r.choice(("selector", "link", "link"))
        text, tokens = (
            negative(r, kind)
            if r.random() < 0.1
            else (selector if kind == "selector" else link)(r, split)
        )
        text = " ".join(text.split())
        key = fingerprint(text)
        if key in deny or key in seen:
            continue
        seen.add(key)
        yield dict(kind=kind, text=text, tokens=tokens)
