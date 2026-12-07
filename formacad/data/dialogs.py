"""Fixed synthetic pending edits. Never use case order, design ID or split as input."""

import random
import re

PANELS = {"train": (0, 128), "validation": (128, 24), "test": (152, 48)}
FIELDS = ("width", "height", "diameter")
# Held-out panels recombine familiar words and introduce new ones.
STYLES = {
    "train": (
        ("{verb} the {field}", "please {verb} {field}", "{field} should {verb}"),
        (("increase", "decrease"), ("grow", "shrink")),
        ("yes", "go ahead", "confirm that"),
        ("reverse that", "opposite direction please", "do the opposite"),
        ("instead", "correction", "actually"),
        ("cancel", "stop", "leave it alone"),
    ),
    "validation": (
        ("{verb} {field} please", "could you {verb} the {field}"),
        (("grow", "shrink"), ("expand", "contract")),
        ("yes", "that works"),
        ("reverse that", "switch direction"),
        ("actually", "on reflection"),
        ("stop", "never mind"),
    ),
    "test": (
        ("please {verb} the {field}", "can we {verb} {field}"),
        (("increase", "decrease"), ("enlarge", "reduce")),
        ("go ahead", "sounds good"),
        ("do the opposite", "other way around"),
        ("instead", "scratch that"),
        ("cancel", "forget the change"),
    ),
}


def cases(split):
    """Eight ordered cases per independent design. Amount is an external positive step."""
    start, count = PANELS[split]
    templates, verbs, confirms, reversals, corrections, cancels = STYLES[split]
    rows = []
    for group in range(start, start + count):
        rng = random.Random(5200000 + group)
        height = float(rng.randint(19, 44))
        through = rng.choice((True, False))
        program = dict(
            solid="box",
            through=through,
            width=60 + ((73 * group) % 200) / 4,
            length=float(rng.randint(40, 80)),
            height=height,
            diameter=float(rng.randint(7, 21)),
            depth=height if through else float(rng.randint(4, 15)),
            center=[float(rng.randint(-25, 25)) for _ in range(3)],
        )
        amount = rng.choice((0.25, 0.5, 1.0, 2.0))

        def add(first, last, label):
            rows.append(
                dict(
                    group=group,
                    program={**program, "center": program["center"].copy()},
                    turns=[first, last],
                    label=label,
                    amount=amount,
                )
            )

        def pair(field):
            template = rng.choice(templates)
            return [template.format(field=field, verb=verb) for verb in rng.choice(verbs)]

        pending, replacement, reverse = rng.sample(FIELDS, 3)
        first = pair(pending)
        yes = rng.choice(confirms)
        add(first[0], yes, pending + "+")
        add(first[1], yes, pending + "-")
        corrected = pair(replacement)
        for command, sign in zip(corrected, "+-", strict=True):
            add(rng.choice(first), rng.choice(corrections) + ", " + command, replacement + sign)
        opposite = rng.choice(reversals)
        up, down = pair(reverse)
        add(up, opposite, reverse + "-")
        add(down, opposite, reverse + "+")
        add(rng.choice(first) + " or " + rng.choice(corrected) + "?", yes, "ask")
        add(rng.choice(first), rng.choice(cancels), "ask")
    return rows


def _direct(text):
    """Small closed grammar, derived only from the training vocabulary."""
    words = text.removeprefix("please ").removesuffix(" please").replace(" the ", " ").split()
    if len(words) == 3 and words[1] == "should":
        words = [words[2], words[0]]
    signs = {"increase": "+", "grow": "+", "decrease": "-", "shrink": "-"}
    if len(words) == 2 and words[0] in signs and words[1] in FIELDS:
        return words[1] + signs[words[0]]
    return "ask"


def rules(turns):
    """Reference parser. Unrecognized, cancelled and ambiguous requests abstain."""
    if len(turns) != 2:
        return "ask"
    first, last = (text.strip().lower() for text in turns)
    correction = re.fullmatch(r"(?:instead|actually|correction), (.+)", last)
    if correction:
        return _direct(correction[1])
    pending = _direct(first)
    if last in ("yes", "go ahead", "confirm that"):
        return pending
    if pending != "ask" and last in (
        "reverse that",
        "opposite direction please",
        "do the opposite",
    ):
        return pending[:-1] + ("+" if pending.endswith("-") else "-")
    return "ask"
