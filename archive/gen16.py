"""Curved supports and reviewable relationship suggestions on sectioned plates."""

from . import curve16, gen15, relations16
from .hybrid_native import require


def decorate(a):
    for item in [a, *a.get("candidates", [])]:
        item["mode"] = "gen16"
        if item["route"] == "sections15":
            item["suggestions"] = relations16.rank(item)
    return a


class Parser:
    def __init__(self, **kwargs):
        self.plates = gen15.load(**kwargs)

    def inspect(self, prompt, answers=None):
        if curve16.eligible(prompt):
            require(answers is None, "Use dimension edits for an arch.")
            q = curve16.predict(prompt)
            return dict(
                mode="gen16",
                route="curve16",
                prompt=prompt,
                request=q,
                geometry=curve16.validate(q),
                pending=[],
                questions=[],
                review_required=True,
            )
        return decorate(self.plates.inspect(prompt, answers=answers))


def load(**kwargs):
    return Parser(**kwargs)


def replay(a):
    if a["route"] == "curve16":
        return curve16.predict(a["prompt"])
    q = gen15.replay(a)
    if a["route"] == "sections15":
        require(
            a.get("suggestions") == relations16.rank(a),
            "Suggestions changed. Reopen the original proposal.",
        )
    return q


def answer(a, answers, weights=None):
    require(replay(a) == a["request"], "Proposal changed since inference.")
    return decorate(gen15.answer(a, answers, weights=weights))


def suggestions(a):
    """Unanswered predictions. Single-option confirmations carry no learned evidence."""
    return {
        c["key"]: c["suggested"]
        for c in a.get("suggestions", [])
        if c["key"] not in a["trace"]["answers"] and len(c["options"]) > 1
    }


def hypothesis(a):
    """Score optional predictions without claiming that a person confirmed them."""
    values = suggestions(a)
    if not values:
        return a
    b = answer(a, values)
    # This is deliberately not an exportable or replayable proposal.
    return dict(
        request=b["request"],
        predictions=values,
        pending=[
            *a.get("pending", []),
            *[
                c
                for c in a["suggestions"]
                if not c["required"] and c["key"] in values and values[c["key"]] != "independent"
            ],
        ],
        trace=a["trace"],
        simulation=True,
    )
