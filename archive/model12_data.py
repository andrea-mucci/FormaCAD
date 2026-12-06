"""Annotated four to eight feature programs with varied surface realizations."""

from random import Random
from . import model9 as m, model11_data as old

MAX = 8
COUNT = 4096
ORDINAL = "zero first second third fourth fifth sixth seventh eighth".split()
NAMES = dict(
    hole=["hole", "bore", "hole"],
    rectangle=["window", "opening", "window"],
    pocket=["pocket", "pocket"],
    boss=["boss", "post", "boss"],
)
AFTER = dict(diameter="across", length="long", width="wide", height="high", recess="deep")


def scan(text):
    return m.scan(text, max_features=MAX, limit=400)


def varied(r, q):
    params = q["parameters"]
    ops = [f["kind"] for f in q["features"]]
    dims = r.choice([" x ", " by "]).join(
        f"[{k}:{params[k]}]" for k in ("width", "depth", "thickness")
    )
    parts = [
        r.choice(
            [
                f"[plate:plate] {dims} mm",
                f"Start with a {dims} mm [plate:plate]",
                f"I need a [plate:plate] measuring {dims} mm",
            ]
        )
    ]
    layout = []
    for i, op in enumerate(ops, 1):
        noun = f"[f{i}:{r.choice(NAMES[op])}]"
        phrases = []
        values = []
        coords = {}
        for field in m.w.FIELDS[op]:
            key = m.w.name(i, field)
            label = "depth" if field == "recess" else field
            if key in params:
                n = params[key]
                values.append(n)
                v = f"[{key}:{n}]"
                if field in ("x", "y"):
                    coords[field] = v
                    continue
                amount = v + r.choice(["", " mm"])
                phrases.append(
                    r.choice(
                        [f"{label} {amount}", f"{label} of {amount}", f"{amount} {AFTER[field]}"]
                    )
                )
            else:
                rel = q["relations"][key]
                j = int(rel["source"][1])
                refs = [f"feature {j}", f"the {ORDINAL[j]}"]
                if ops.count(ops[j - 1]) == 1:
                    refs.extend(["the " + name for name in NAMES[ops[j - 1]]])
                ref = r.choice(refs)
                negative = rel["scale"] == -1
                values.append(("-" if negative else "") + rel["source"])
                verb = (
                    r.choice(["opposite of", "negative of", "opposite"])
                    if negative
                    else r.choice(
                        ["same as", "tied to", "follows", "tracks", "matches", "linked to"]
                    )
                )
                join = (
                    " "
                    if verb in ("follows", "tracks", "matches")
                    else r.choice([" ", " should be ", " is ", " "])
                )
                phrases.append(f"{label}" + join + f"[{key}:{verb} {ref}]")
        if len(coords) == 2 and r.random() < 0.72:
            phrases.append(
                r.choice(["centered on ", "at ", "at "]) + f"({coords['x']}, {coords['y']})"
            )
        else:
            for k, v in coords.items():
                phrases.append(r.choice([k + " ", "at " + k + " ", k + " is "]) + v)
        layout.append((op, *values))
        r.shuffle(phrases)
        verb = r.choice(
            ["Add a ", "Then put a ", "I want a ", "Next a ", "", "Make a ", "Place a "]
        )
        parts.append(verb + noun + " " + r.choice([", ", " and ", " ", ", "]).join(phrases))
    raw = ". ".join(parts) + "."
    return old.annotated(raw, layout, *(params[k] for k in ("width", "depth", "thickness")), MAX)


def render(r, ops=None, *, style=None):
    row = old.render(r, ops, max_features=MAX)
    if style is None:
        style = r.choice(["deferred", "varied", "varied"])
    if style == "deferred":
        return row
    if style == "varied":
        return varied(r, row["request"])
    raise ValueError("Unknown wording style")


def public_rows():
    r = Random(1201)
    for _ in range(COUNT):
        yield render(r)
