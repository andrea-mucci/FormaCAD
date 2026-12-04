"""Compare the scaled dimension reader with earlier editable interpretations."""

from . import gen9, model10
from .hybrid_native import require

ROUTES = (*gen9.ROUTES, "model10")


def replay(candidate):
    if candidate["route"] == "model10":
        return model10.replay(candidate)
    return gen9.replay(candidate)


class Parser(gen9.Parser):
    whole_routes = (*gen9.Parser.whole_routes, "model10")

    def __init__(self, *, dimension_weights=model10.WEIGHTS, **kwargs):
        super().__init__(**kwargs)
        self.dimension_weights = dimension_weights

    @staticmethod
    def dimensions(text, weights, label):
        candidate = model10.predict(text, weights)
        candidate["source"] += " (" + label + ")"
        candidate["trace"]["checkpoint_role"] = label
        candidate["trace"]["interpreted_text"] = text
        candidate["warnings"].append(
            "Review the converted measurements and linked fields. "
            "The highlighted words describe the original prediction."
        )
        return candidate

    def decoders(self):
        previous = super().decoders() if self.include_previous else []
        # Compare both sizes on the same reading. The inherited selector
        # merges exact agreement and retains competing graphs for review.
        if self.include_previous and self.reference_weights != self.dimension_weights:
            previous.append(
                (
                    "reference dimension reader",
                    lambda text: self.dimensions(
                        text, self.reference_weights, "reference checkpoint"
                    ),
                )
            )
        return [
            *previous,
            (
                "dimension reader",
                lambda text: self.dimensions(text, self.dimension_weights, "dimension checkpoint"),
            ),
        ]

    def inspect(self, prompt):
        result = super().inspect(prompt)
        for item in [result, *result["candidates"]]:
            item["mode"] = "gen10" if self.include_previous else "gen10-whole"
            if item["route"] == "model10":
                require(replay(item) == item["request"], "Dimension program failed replay.")
        return result


def load(**kwargs):
    return Parser(**kwargs)
