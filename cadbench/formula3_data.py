"""Synthetic linear instruction supervision. Labels come from construction, never parsing."""

import random

from .gen_data import ORDINAL

WRAPS = {
    "train": [
        "set T to E",
        "make T equal to E",
        "keep T at E",
        "T equals E",
        "T = E",
        "use E for T",
        "for T take E",
        "let T be E",
        "T should be E",
        "E gives T",
        "calculate T as E",
        "drive T with E",
        "make E the value of T",
        "place T E",
        "T is E",
        "T should track E",
        "define T as E",
        "T needs to be E",
        "put T at E",
        "link T to E",
        "use E to set T",
        "keep T equal to E",
        "T follows E",
        "size T using E",
        "T must stay at E",
    ],
    "validation": ["T should equal E", "take E as T", "use E when setting T", "have T follow E"],
    "test": [
        "please keep T equal to E after edits",
        "to calculate T use E",
        "let E determine T",
        "T must always follow E",
        "for T I want E",
        "E should give the value of T",
    ],
}
PAIRS = {
    "average": [
        "the midpoint between A and B",
        "the average of A and B",
        "the mean of A and B",
        "halfway between A and B",
        "midway between A and B",
        "the midpoint of A and B",
        "the arithmetic mean of A and B",
        "half the sum of A and B",
        "the average between A and B",
        "A averaged with B",
        "exactly halfway from A to B",
    ],
    "sum": [
        "the sum of A and B",
        "A plus B",
        "A + B",
        "A added to B",
        "A increased by B",
        "A and B added together",
        "the total of A and B",
        "A combined with B",
    ],
    "difference": [
        "the difference between A and B",
        "A minus B",
        "A - B",
        "A less B",
        "A reduced by B",
        "A with B subtracted",
    ],
    "reverse": ["B subtracted from A", "subtract B from A", "B taken away from A"],
}


def ref(rng, owner, field):
    if type(owner) is int:
        who = rng.choice(
            [
                f"feature {owner}",
                f"operation {owner}",
                f"feature #{owner}",
                ORDINAL[owner - 1] + " feature",
            ]
        )
    else:
        who = owner
    return rng.choice(
        [who + " " + field, who + "'s " + field, field + " of " + who, field + " on the " + who]
    )


def example(r, split):
    i = r.randint(4, 16)
    angle = r.random() < 0.08
    fields = (
        ["angle", "tilt"]
        if angle
        else ["x", "y", "height", "diameter", "recess", "width", "length", "bore"]
    )
    t = ref(r, i, r.choice(fields))
    pool = [(j, f) for j in [*range(1, i), "parent"] for f in fields]
    if not angle:
        pool.extend(("plate", f) for f in ["width", "depth", "thickness"])
    pair = r.random() < 0.52
    n = 2 if pair or r.random() < 0.45 else r.choices([3, 4, 5, 6, 7, 8], [6, 4, 2, 1, 1, 1])[0]
    names = [ref(r, *p) for p in r.sample(pool, n)]
    if pair:
        group = r.choice(list(PAIRS))
        expr = r.choice(PAIRS[group])
        if group == "reverse":
            names.reverse()
            expr = expr.translate(str.maketrans("AB", "BA"))
        labels = dict(
            average=["half", "half"],
            sum=["one", "one"],
            difference=["one", "-one"],
            reverse=["-one", "one"],
        )[group]
        expr = expr.replace("A", names[0]).replace("B", names[1])
    else:
        group = "weighted"
        expr = ""
        labels = []
        for j, name in enumerate(names):
            neg = j > 0 and r.random() < 0.5
            op = (
                r.choice([" minus ", " - ", " less ", " reduced by "])
                if neg
                else r.choice([" plus ", " + ", " increased by "])
            )
            key = r.choice(
                ["one", "one", "half", "twice", "quarter", "third", "copy", "copy", "copy"]
            )
            value = r.choice(
                ["0.1", "1/4", "3/2", "0.75", "4", "7/8"]
                if split != "test"
                else ["0.385", "13/17", "2.37"]
            )
            factors = dict(
                one=[""],
                half=["half of ", "half ", "one half of "],
                twice=["twice ", "double ", "twice the "],
                quarter=["a quarter of ", "one quarter of ", "a quarter "],
                third=["one third of ", "a third of "],
                copy=[value + " times ", value + " * "],
            )
            expr += (op if j else "") + r.choice(factors[key]) + name
            labels.append(("-" if neg else "") + key)
    if r.random() < 0.65:
        neg = r.random() < 0.5
        op = (
            r.choice(
                [" minus ", " - ", " less ", " reduced by ", " then subtract ", " taking off "]
            )
            if neg
            else r.choice([" plus ", " + ", " increased by ", " then add ", " adding "])
        )
        unit = r.choice(["deg", "degrees"]) if angle else r.choice(["mm", "cm", "in"])
        expr += op + r.choice(["1", "2.5", "1/3", "4", "0.25"]) + " " + unit
        labels.append("-offset" if neg else "offset")
    wrap = r.choice(WRAPS[split])
    labels.insert(0 if wrap.index("T") < wrap.index("E") else len(labels), "target")
    return dict(text=wrap.replace("T", t).replace("E", expr), labels=labels, group=group)


def data(split):
    n, seed = {"train": (14400, 7401), "validation": (900, 7402), "test": (900, 7403)}[split]
    r = random.Random(seed)
    return [example(r, split) for _ in range(n)]
