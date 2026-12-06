"""Deterministic synthetic designs with separate operation orders and wording tests."""

from itertools import product
from random import Random

from . import whole7 as w
from .hybrid_native import require

ORDERS = [o for n in (2, 3) for o in product(list(w.FIELDS)[1:], repeat=n)]
HELD = set(Random(701).sample(ORDERS, 16))


def supervise(text, request):
    words, values = w.tokens(text)
    trace = w.alignment(words, values)
    require(
        w.lower(trace)["request"] == request, "Reviewed graph differs from the explicit prompt."
    )
    return dict(words=words, indices=list(values), trace=trace)


def sample(r, ops, style=False):
    p = dict(width=r.randrange(106, 157), depth=r.randrange(65, 99), thickness=r.randrange(8, 14))
    links = {}
    fs = []
    parts = [
        ("Please use a slab" if style else "Plate")
        + f" {p['width']} x {p['depth']} x {p['thickness']} mm"
    ]
    for i, op in enumerate(ops, 1):
        dims = dict(
            x=(-r.randrange(29, 41), r.randrange(29, 41), r.randrange(-3, 4))[i - 1],
            y=r.randrange(-13, 14),
            diameter=r.randrange(6, 15),
            length=r.randrange(10, 18),
            width=r.randrange(6, 13),
            height=r.randrange(3, 9),
            recess=r.randrange(2, 6),
        )
        labels = list(w.FIELDS[op])
        if style:
            labels.reverse()
        else:
            r.shuffle(labels)
        f = dict(kind=op, mirror="none", x_from="center", y_from="center")
        fields = []
        for k in labels:
            key = f"f{i}_{k}"
            f[k] = key
            sources = [j for j, prev in enumerate(fs, 1) if k in prev and (k != "x" or i == 2)]
            if sources and r.random() < 0.46:
                j = r.choice(sources)
                sign = -1 if k == "x" or (k == "y" and r.random() < 0.30) else 1
                links[key] = dict(source=f"f{j}_{k}", scale=sign, offset=0)
                word = (
                    ("negative" if style else "opposite")
                    if sign < 0
                    else ("matching" if style else "same")
                )
                value = f"{word} as {'operation' if style else 'feature'} {j}"
            else:
                p[key] = dims[k]
                value = f"{dims[k] / 10:g} cm" if style else f"{dims[k]} mm"
            label = "dia" if style and k == "diameter" else k
            fields.append(f"{label} = {value}" if style else f"{label} {value}")
        fs.append(f)
        noun = (
            dict(
                hole="bore",
                rectangle="rectangular opening",
                pocket="cylindrical pocket",
                boss="cylindrical boss",
            )[op]
            if style
            else ("rectangular window" if op == "rectangle" else op)
        )
        verb = r.choice(
            ["", dict(hole="drill a ", rectangle="cut a ", pocket="mill a ", boss="raise a ")[op]]
        )
        parts.append(
            ("place a " if style else verb)
            + noun
            + " with "
            + (" and " if style else ", ").join(fields)
        )
    request = dict(parameters=p, features=fs, edits=[])
    if links:
        request["relations"] = links
    return dict(text=(", then " if style else ". ").join(parts) + ".", request=request)


def training():
    r = Random(702)
    for order in ORDERS:
        if order not in HELD:
            for _ in range(60):
                yield sample(r, order)


def evaluation():
    r = Random(703)
    for order in sorted(HELD):
        for _ in range(4):
            yield dict(suite="orders", **sample(r, order))
    for order in ORDERS:
        if order not in HELD:
            yield dict(suite="wording", **sample(r, order, True))
