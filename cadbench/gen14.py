"""Compare order-robust readings and compile advanced plate proposals for review."""

from . import advanced14, gen12, gen13, model14, pattern14, search4
from .hybrid_native import require

ROUTES = (*gen13.ROUTES, "model14", "advanced14", "linked14")


def replay(a):
    if a["route"] == "advanced14":
        t = a["trace"]
        if "original_pattern" in t:
            require(
                pattern14.normalize(t["original_pattern"]) == t["prompt"],
                "Pattern replay mismatch.",
            )
        if "clarification" in t:
            from . import clarify14

            require(
                clarify14.rebuild(**t["clarification"]) == t["prompt"],
                "Clarification replay mismatch.",
            )
        return advanced14.replay(a)
    if a["route"] == "model14":
        return model14.replay(a)
    if a["route"] == "linked14":
        t = a["trace"]
        return gen12.constrain(replay(t["base"]), t["links"])
    return gen13.replay(a)


def link(a, links, prompt):
    require(
        len(a["candidates"]) == 1 and not a["clarification"],
        "Resolve the base design before adding links.",
    )
    require(a["route"] in ROUTES, "Use a replayable plate design for links.")
    q = gen12.constrain(a["request"], links)
    base = {k: a[k] for k in ("route", "source", "trace", "request")}
    item = dict(
        route="linked14",
        source=a["source"] + " with explicit links",
        trace=dict(base=base, links=links),
        request=q,
        reading=None,
        bindings=[b for b in a["bindings"] if b["parameter"] in q["parameters"]],
        questions=a["questions"],
        warnings=[*a["warnings"], "Check the live links after editing their source dimensions."],
    )
    return search4.select([item], 1, [], prompt)


class Parser(gen13.Parser):
    whole_routes = (*gen13.Parser.whole_routes, "model14")

    def __init__(self, *, long_weights=model14.WEIGHTS, **kwargs):
        super().__init__(**kwargs)
        self.reader14 = long_weights

    def neural14(self, text):
        if not model14.eligible(text):
            return None
        a = model14.predict(text, self.reader14)
        a["trace"]["interpreted_text"] = text
        a["warnings"].append("Review dimension assignments, units and live links.")
        return a

    def decoders(self):
        previous = super().decoders() if self.include_previous else []
        return [*previous, ("Gen-14 reader", self.neural14)]

    def inspect(self, prompt):
        require(
            isinstance(prompt, str) and 0 < len(prompt) <= 6000,
            "Supply a short dimensioned request.",
        )
        body, *links = gen12.LINK.split(prompt)
        if links:
            require(self.include_previous, "Use combined mode for explicit links.")
            body += "."
        if self.include_previous and pattern14.TRIGGER.search(body):
            result = search4.select([pattern14.predict(body)], 1, [], body)
        elif self.include_previous and advanced14.eligible(body):
            a = advanced14.predict(body)
            result = search4.select([a], 1, [], body)
        else:
            result = super().inspect(body)
        if links:
            result = link(result, links, prompt)
        for a in [result, *result["candidates"]]:
            a["mode"] = "gen14" if self.include_previous else "gen14-whole"
            if a["route"] in ("model14", "advanced14", "linked14"):
                require(replay(a) == a["request"], "Gen-14 replay mismatch.")
        return result


def load(**kwargs):
    return Parser(**kwargs)
