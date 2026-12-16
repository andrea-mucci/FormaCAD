"""A fixed-size substitute for the last half of the Gen-71 drawing quartets.

One drawing, four ways to keep its dimensions and two reasons to ask.
Match vocabulary and batch shapes to the reference. All quantities including
obsolete ones remain in the text. Focus labels refer to occurrences, not values.
"""

from functools import lru_cache
from random import Random

from formacad.data import design_amendments, design_bindings, design_grounding
from formacad.data.design_requests import Example

TRAIN_SIZE = design_grounding.TRAIN_SIZE
GROUPS = 8_000
PREFIX = TRAIN_SIZE - 6 * GROUPS
_KEEP = (
    "keep {a}",
    "use the original {a}",
    "{a} stands",
    "do keep {a}",
    "I wrote {a} and I want to keep it",
    "keep the original spec of {a}",
)
_WITHDRAW = (
    "do not use {a}",
    "omit the original {a}",
    "{a} is now undecided",
    "I wrote {a}. Leave that dimension open",
    "do not keep {a}",
    "leave {a} off the drawing for now",
)
_OLD_FIRST = (
    "original spec: {b}. Now use {a}",
    "do not use {b}. Use {a}",
    "I wrote {b}. Now use {a}",
    "omit {b} and use {a}",
    "move from {b} to {a}",
    "I wrote {b}. Make that {a}",
)
_NEW_FIRST = (
    "use {a}, not {b}",
    "now use {a}. Do not use {b}",
    "keep {a} and omit {b}",
    "make it {a}, not {b}",
    "now {a}. Original: {b}",
    "use {a}. Omit {b}",
)
_BOTH = (
    "use both {a} and {b}",
    "keep {a} and {b}",
    "{a} and {b} must both apply",
    "I want {a}. I also need {b}",
)


@lru_cache(maxsize=1)
def _group(index):
    # Reuse the drawing and presentation generator. Do not reuse the four
    # amendment prompts, whose vocabulary is different from the reference.
    kept, _, withdrawn, _ = design_amendments._quartet(index)
    item, _, direction, basis, _, original = kept
    graph = item.target
    key = withdrawn[1]
    field = item.roles.index(key)
    rng = Random(73_000_000 + index)
    family = graph.ops[0]
    label = design_bindings._label(key, family, basis, rng)
    amount = graph.values[key]
    other = design_amendments._other_value(graph, key, rng)
    form = rng.choice(("{l} {q}", "{l} of {q}", "{l} = {q}", "{l} at {q}"))

    def render(value):
        quantity = design_bindings._quantity(key, value, family, basis, direction, rng)
        phrase = form.format(l=label, q=quantity)
        if key == "twist":
            phrase += f" {direction} from bottom to top viewed from above"
        return phrase

    active, old = render(amount), render(other)
    phrases = {
        name: phrase.replace("both mating pairs", "both fits") for name, phrase in original.items()
    }
    phrases[key] = active
    # Use the same drafting vocabulary as the retained quartets.
    intro = (
        rng.choice(design_grounding._START[family])
        if family in design_grounding._START
        else (
            rng.choice(("Draw ", "Make me ", "I need "))
            + rng.choice(design_bindings._SUBJECTS[family])
        )
    )
    for op in graph.ops:
        if op in design_bindings._FEATURES:
            intro += ". Add " + rng.choice(design_bindings._FEATURES[op])
    separator = rng.choice((", ", "; ", ". ", "\n"))
    rows = []
    for slot, templates in enumerate((("{a}",), _KEEP, _OLD_FIRST, _NEW_FIRST, _WITHDRAW, _BOTH)):
        a, b = active, old
        if slot == 5 and index % 2:
            a, b = b, a
        clauses = list(phrases.values())
        clauses[field] = rng.choice(templates).format(a=a, b=b)
        prompt = intro + ". " + separator.join(clauses) + "."
        roles = list(item.roles)
        if slot in (2, 3, 5):
            roles.insert(field + int(slot == 3), "ignore")
        if slot < 4:
            row = (
                Example(prompt, graph, tuple(roles)),
                None,
                direction,
                basis,
                "complete",
                phrases,
            )
        else:
            issue = "omission" if slot == 4 else "conflict"
            row = (
                Example(prompt, None, ("ignore",) * len(roles)),
                key if slot == 4 else None,
                None,
                None,
                issue,
                None,
            )
        rows.append(row)
    return rows, field


def annotated(i: int):
    if type(i) is not int or not 0 <= i < TRAIN_SIZE:
        raise ValueError("invalid training index")
    if i < PREFIX:
        return design_grounding.annotated(i)
    group, slot = divmod(i - PREFIX, 6)
    *fields, sources = _group(group)[0][slot]
    return *fields, sources.copy() if sources else None


def focus(i: int):
    """Occurrence and role pairs on the named quantity only. No labels on conflicts."""
    if type(i) is not int or not 0 <= i < TRAIN_SIZE:
        raise ValueError("invalid training index")
    if i < PREFIX:
        return ()
    group, slot = divmod(i - PREFIX, 6)
    if slot == 5:
        return ()
    rows, field = _group(group)
    roles = rows[slot][0].roles
    return tuple((j, roles[j]) for j in range(field, field + 1 + int(slot in (2, 3))))


def example(i: int) -> Example:
    return annotated(i)[0]
