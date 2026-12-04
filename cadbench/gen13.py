"""Reviewed long-program reader with a separate explicit pattern compiler."""

from . import draft13, gen12, model13
from .hybrid_native import require

ROUTES = (*gen12.ROUTES, "model13", "draft13")


def replay(a):
    if a["route"] == "draft13":
        state = draft13.rebuild(**a["trace"])
        require(not state["missing"], "Incomplete replay.")
        return state["request"]
    return gen12.replay(a)


class Parser(gen12.Parser):
    whole_routes = (*gen12.Parser.whole_routes, "model13")

    def __init__(self, *, long_weights=model13.WEIGHTS, **kwargs):
        super().__init__(**kwargs)
        self.reader13 = long_weights

    def neural13(self, text):
        if not model13.eligible(text):
            return None
        a = model13.predict(text, self.reader13)
        a["trace"]["interpreted_text"] = text
        a["warnings"].append("Check the units, order and references in the normalized reading.")
        return a

    def decoders(self):
        previous = super().decoders() if self.include_previous else []
        return [*previous, ("Gen-13 reader", self.neural13)]

    def inspect(self, prompt):
        if self.include_previous and draft13.dedicated(prompt):
            return draft13.proposal(draft13.rebuild(prompt))
        result = super().inspect(prompt)
        for a in [result, *result["candidates"]]:
            a["mode"] = "gen13" if self.include_previous else "gen13-whole"
            if a["route"] == "model13":
                require(replay(a) == a["request"], "Gen-13 replay mismatch.")
        return result


def load(**kwargs):
    return Parser(**kwargs)
