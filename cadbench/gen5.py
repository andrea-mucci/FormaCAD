"""Generate advanced operations, validate solids and resolve well-supported readings."""

import re

from . import finish4, gen, gen4, human5, ops5, policy5
from .hybrid_native import require

# Keep the shared noun in "upper or lower edges". A placement reference
# needs a different rewrite, e.g. "from the left edge".
EDGE_PAIR = re.compile(
    r"\b(top|upper|bottom|lower|vertical|upright)\s+or\s+(?:the\s+)?"
    r"(top|upper|bottom|lower|vertical|upright)(?=\s+(?:(?:outside|outer|plate|exterior)\s+)*(?:edges|rim|perimeter)\b)",
    re.I,
)


def normalize_extension(sentence):
    """Map local vocabulary only. Preserve signs, dimensions, units and negations."""
    text = re.sub(r"\barrange(?=\s+(?:feature|operation)\s+#?\d)", "array", sentence, flags=re.I)
    if ops5.CUE.search(text):
        text = re.sub(r"\b(pitch|spacing|step)\s+of\b", r"\1", text, flags=re.I)
    if finish4.CUE.search(text):
        text = re.sub(r"\bunderside(?=\s+(?:perimeter|rim|edges))", "bottom", text, flags=re.I)
        text = re.sub(r"\btopside(?=\s+(?:perimeter|rim|edges))", "top", text, flags=re.I)
    return text


class Parser(gen4.Parser):
    def __init__(self, *, segment_weights=None, intent_weights=None):
        super().__init__(segment_weights, intent_weights or human5.WEIGHTS)

    def interpretations(self, prompt):
        last = gen.SENTENCE.split(prompt.strip().removesuffix("."))[-1]
        pair = EDGE_PAIR.search(last)
        if pair and finish4.CUE.search(last):
            require(
                len(re.findall(r"\bor\b", prompt, re.I)) == 1, "Specify one alternative at a time."
            )
            start = prompt.rindex(last)
            return [
                (edge + " edges", prompt[:start] + EDGE_PAIR.sub(edge, last))
                for edge in pair.groups()
            ]
        return super().interpretations(prompt)

    def split_extensions(self, text):
        parts = [s.strip() for s in gen.SENTENCE.split(text.strip().removesuffix("."))]
        normalized = [normalize_extension(s) for s in parts]
        if parts == normalized:
            return ops5.split(text)
        body, spec, finish, trace = ops5.split(". ".join(normalized) + ".")
        require(
            trace and parts[: -len(trace)] == normalized[: -len(trace)],
            "Unrecognized advanced instruction.",
        )
        for record, raw in zip(trace, parts[-len(trace) :], strict=True):
            if record["text"] != raw:
                record["original"] = raw
        return body, spec, finish, trace

    def inspect(self, prompt):
        proposal = super().inspect(prompt)
        for item in [proposal, *proposal["candidates"]]:
            item["mode"] = "gen5"
        return policy5.apply(prompt, proposal)


def load(*, segment_weights=None, intent_weights=None):
    return Parser(segment_weights=segment_weights, intent_weights=intent_weights)
