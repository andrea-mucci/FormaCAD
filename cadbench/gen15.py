"""Review sectioned proposals, resolve named choices and retain Gen-14 prose support."""

from . import gen14, search4, sections15
from .hybrid_native import require

ROUTES = (*gen14.ROUTES, "sections15")


def pending(trace):
    return [c for c in trace["choices"] if c["required"] and c["key"] not in trace["answers"]]


def replay(a):
    if a["route"] != "sections15":
        return gen14.replay(a)
    request = sections15.replay(a)
    trace = a["trace"]
    require(
        a.get("prompt", trace["prompt"]) == trace["prompt"]
        and a.get("pending", pending(trace)) == pending(trace),
        "The saved prompt or outstanding questions changed.",
    )
    return request


def _mark(result):
    for item in [result, *result.get("candidates", [])]:
        item["mode"] = "gen15"
    return result


def _review(a):
    a["pending"] = pending(a["trace"])
    result = search4.select([a], 1, [], a["trace"]["prompt"])
    require(replay(result) == result["request"], "Gen-15 replay mismatch.")
    return _mark(result)


class Parser:
    def __init__(self, *, section_weights=None, **kwargs):
        self.section_weights = section_weights
        self.previous_options = kwargs
        self.previous = None

    def inspect(self, prompt, answers=None):
        require(
            isinstance(prompt, str) and 0 < len(prompt) <= 6000,
            "Supply a short dimensioned request.",
        )
        if sections15.eligible(prompt):
            a = sections15.predict(prompt, weights=self.section_weights, answers=answers)
            return _review(a)
        require(answers is None, "Named answers need a sectioned proposal.")
        if self.previous is None:
            self.previous = gen14.load(**self.previous_options)
        return _mark(self.previous.inspect(prompt))


def load(**kwargs):
    return Parser(**kwargs)


def answer(proposal, answers, weights=None):
    """Rebuild from the original words. Keys omitted from this turn keep their answers."""
    require(proposal.get("route") == "sections15", "Select a sectioned Gen-15 proposal.")
    require(isinstance(answers, dict) and answers, "Supply a nonempty JSON object of answers.")
    require(replay(proposal) == proposal["request"], "The saved proposal differs from replay.")
    trace = proposal["trace"]
    options = {c["key"]: c["options"] for c in trace["choices"]}
    require(
        all(key in options and value in options[key] for key, value in answers.items()),
        "Choose one of the listed answers for each named field.",
    )
    if weights is not None:
        previous = sections15.predict(trace["prompt"], weights=weights, answers=trace["answers"])
        require(
            previous["trace"] == trace,
            "This checkpoint disagrees with the saved decisions.",
        )
    return _review(sections15.revise(proposal, answers))
