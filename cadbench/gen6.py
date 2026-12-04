"""Whole-program generation with a separately measurable fallback and learned review decisions."""

from . import ask6, feedback6, gen4, gen5, language6, policy5, search4, whole6
from .hybrid_native import require


def replay(a):
    return whole6.replay(a) if a["route"] == "whole6" else gen4.replay(a)


class Parser(gen5.Parser):
    def __init__(self, *, strict=False, segment_weights=None, intent_weights=None):
        super().__init__(segment_weights=segment_weights, intent_weights=intent_weights)
        self.include_previous = not strict

    def additional(self, text):
        return whole6.predict(text)

    whole_routes = ("whole6",)

    def select(self, proposals, attempted, errors, prompt):
        # Identical named graphs need one editor even if the legacy compiler listed
        # the copied values in a different order. Keep the transformer's bindings.
        unified = [a for a in proposals if a["route"] in self.whole_routes]
        unique = []
        for a in proposals:
            match = next(
                (
                    u
                    for u in unified
                    if u["request"] == a["request"] and u["reading"] == a["reading"]
                ),
                None,
            )
            if match is not None and a is not match:
                match.setdefault("corroborated_by", []).append(a["source"])
            else:
                unique.append(a)
        return search4.select(unique, attempted, errors, prompt)

    def inspect(self, prompt):
        try:
            a = gen4.Parser.inspect(self, prompt)
        except ValueError as original:
            if not self.include_previous or not isinstance(prompt, str) or len(prompt) > 6000:
                raise
            normalized = language6.normalize(prompt)
            if normalized == prompt:
                raise
            try:
                a = gen4.Parser.inspect(self, normalized)
            except ValueError as exc:
                raise original from exc
            for item in [a, *a["candidates"]]:
                item.update(
                    prompt=prompt, normalization=dict(original=prompt, interpreted=normalized)
                )
        for item in [a, *a["candidates"]]:
            item["mode"] = "gen6" if self.include_previous else "gen6-whole"
            if item["route"] == "whole6":
                require(replay(item) == item["request"], "Whole program failed replay.")
        a = feedback6.apply(a)
        return ask6.apply(prompt, policy5.apply(prompt, a))


def load(*, strict=False, segment_weights=None, intent_weights=None):
    return Parser(strict=strict, segment_weights=segment_weights, intent_weights=intent_weights)
