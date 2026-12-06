"""Synthetic four to six feature programs and their field evidence."""

import re
from random import Random
from . import model9 as m, wording7

MAX = 6
PART = (
    "Plate 154 x 74 x 10 mm. Hole X -55 Y 8 diameter 10. "
    "Window X -20 Y same as feature 1 length 18 width 12. "
    "Pocket X 20 Y opposite of feature 2 diameter 16 depth 4. "
    "Boss X 55 Y same as feature 3 diameter same as feature 1 height 5."
)


def target():
    q = wording7.reference(
        [
            ("hole", -55, 8, 10),
            ("rectangle", -20, "f1_y", 18, 12),
            ("pocket", 20, "-f2_y", 16, 4),
            ("boss", 55, "f3_y", "f1_diameter", 5),
        ]
    )
    q["parameters"].update(width=154, depth=74, thickness=10)
    return q


def scan(text):
    return m.scan(text, max_features=MAX, limit=260)


def render(r, ops=None, *, max_features=MAX):
    if ops is None:
        ops = r.choices(m.OPS[1:], k=r.randint(4, max_features))
    n = len(ops)
    xs = [(2 * i + 1 - n) * r.choice([16, 17]) for i in range(n)]
    if r.random() < 0.6:
        r.shuffle(xs)
    width = 2 * max(map(abs, xs)) + r.randint(36, 50)
    depth = r.randint(68, 84)
    thickness = r.randint(9, 13)
    parts = [f"[plate:plate] [width:{width}] x [depth:{depth}] x [thickness:{thickness}] mm"]
    layout = []
    late = []

    def ref(i):
        return r.choice(
            [
                f"feature {i}",
                f"feature {i}",
                "the "
                + ["", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"][
                    i
                ],
            ]
        )

    for i, op in enumerate(ops, 1):
        noun = f"[f{i}:" + m.NOUN[m.OPS.index(op)] + "]"
        values = []
        phrases = []
        for field in m.w.FIELDS[op]:
            label = "depth" if field == "recess" else field
            key = m.w.name(i, field)
            sources = [
                j
                for j in range(1, i)
                if field in m.w.FIELDS[ops[j - 1]] and (field != "x" or xs[j - 1] == -xs[i - 1])
            ]
            defer = r.random() < 0.16
            if sources and r.random() < 0.49:
                j = r.choice(sources)
                negative = field == "x" or (field == "y" and r.random() < 0.38)
                value = ("-" if negative else "") + m.w.name(j, field)
                source = ref(j)
                if defer and not negative and r.random() < 0.5:
                    late.append(f"[{key}:link {ref(i)} {label} to {source}]")
                    values.append(value)
                    continue
                verb = (
                    r.choice(["opposite of", "negative of"])
                    if negative
                    else r.choice(["same as", "linked to", "tied to", "same as"])
                )
                body = f"{label} [{key}:{verb} {source}]"
            else:
                value = dict(
                    x=xs[i - 1],
                    y=r.randint(-13, 13),
                    diameter=r.randint(8, 16),
                    length=r.randint(15, 20),
                    width=r.randint(9, 15),
                    recess=r.randint(2, 5),
                    height=r.randint(3, 8),
                )[field]
                suffix = r.choice(["", "", " mm"])
                sep = r.choice([" ", " ", " is ", " of "] if not defer else [" ", " to "])
                body = f"{label}{sep}[{key}:{value}]{suffix}"
            values.append(value)
            if defer:
                late.append(f"Set {ref(i)} {body}")
            else:
                phrases.append(body)
        layout.append((op, *values))
        if r.random() < 0.6:
            r.shuffle(phrases)
        prefix = r.choice(["", "Add a ", "Put a ", "", "Next, a "])
        parts.append(prefix + noun + " " + r.choice([" ", ", ", " and "]).join(phrases))
    r.shuffle(late)
    raw = ". ".join(parts + late) + "."
    return annotated(raw, layout, width, depth, thickness, max_features)


def annotated(raw, layout, width, depth, thickness, max_features):
    text = ""
    spans = {}
    start = 0
    for match in re.finditer(r"\[(\w+):([^\]]+)\]", raw):
        key, value = match.groups()
        text += raw[start : match.start()]
        spans[key] = [len(text), len(text) + len(value)]
        text += value
        start = match.end()
    text += raw[start:]
    q = wording7.reference(layout)
    q["parameters"].update(width=width, depth=depth, thickness=thickness)
    ts = m.scan(text, max_features=max_features, limit=400)
    units = m.units(ts)
    index = {t.start: i for i, t in enumerate(ts)}
    for key, span in list(spans.items()):
        if key in q["parameters"]:
            spans[key] = dict(value=span, unit=list(ts[units[index[span[0]]]][:2]))
        elif key in q.get("relations", {}):
            spans[key] = dict(link=span)
    return dict(text=text, request=q, spans=spans)


def public_rows():
    r = Random(1101)
    for _ in range(2560):
        yield render(r)
