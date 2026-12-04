"""Compare learned cross-feature readings with the established CAD decoders."""

from . import gen8, model9
from .hybrid_native import require

ROUTES = (*gen8.ROUTES, "model9")


def replay(candidate):
    if candidate["route"] == "model9":
        return model9.replay(candidate)
    return gen8.replay(candidate)


class Parser(gen8.Parser):
    whole_routes = (*gen8.Parser.whole_routes, "model9")

    def __init__(self, *, reference_weights=model9.WEIGHTS, **kwargs):
        super().__init__(**kwargs)
        self.reference_weights = reference_weights

    def cross_feature(self, text):
        candidate = model9.predict(text, self.reference_weights)
        candidate["trace"]["interpreted_text"] = text
        candidate["warnings"].append(
            "Check which feature owns each dimension and which earlier field drives each link. "
            "The highlighted words describe the original prediction."
        )
        return candidate

    def decoders(self):
        # Keep established provenance on exact agreement. Distinct valid graphs
        # enter normal clarification, including graphs with equal nominal solids.
        previous = super().decoders() if self.include_previous else []
        return [*previous, ("cross-feature reader", self.cross_feature)]

    def inspect(self, prompt):
        result = super().inspect(prompt)
        for item in [result, *result["candidates"]]:
            item["mode"] = "gen9" if self.include_previous else "gen9-whole"
            if item["route"] == "model9":
                require(replay(item) == item["request"], "Cross-feature program failed replay.")
        return result


def load(**kwargs):
    return Parser(**kwargs)
