"""Add conversational measurement and reference extraction to the reviewed CAD pipeline."""

from . import gen7, model8
from .hybrid_native import require

ROUTES = (*gen7.ROUTES, "model8")


def replay(candidate):
    if candidate["route"] == "model8":
        return model8.replay(candidate)
    return gen7.replay(candidate)


class Parser(gen7.Parser):
    whole_routes = (*gen7.Parser.whole_routes, "model8")

    def __init__(self, *, language_weights=model8.WEIGHTS, **kwargs):
        super().__init__(**kwargs)
        self.language_weights = language_weights

    def multi(self, text):
        # Preserve fully specified programs even when they fail solid checks.
        # A different reading must never silently move an impossible feature.
        if self.include_previous:
            try:
                return super().multi(text)
            except ValueError as exc:
                refusal = str(exc)
        try:
            candidate = model8.predict(text, self.language_weights)
        except ValueError as exc:
            if self.include_previous:
                raise ValueError(f"{exc} Earlier multi-feature reader: {refusal}") from exc
            raise
        # Offsets address this exact reading, which may differ from the original
        # after splitting alternatives or normalizing the wording.
        candidate["trace"]["interpreted_text"] = text
        candidate["warnings"].append(
            "Check each inferred dimension, unit and link against your wording. "
            "A valid solid can still represent a different request."
        )
        return candidate

    def inspect(self, prompt):
        result = super().inspect(prompt)
        for item in [result, *result["candidates"]]:
            item["mode"] = "gen8" if self.include_previous else "gen8-whole"
            if item["route"] == "model8":
                require(replay(item) == item["request"], "Conversational program failed replay.")
        return result


def load(**kwargs):
    return Parser(**kwargs)
