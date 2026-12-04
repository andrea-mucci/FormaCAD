"""Combine longer neural programs with the established reviewed CAD pipeline."""

import re
from . import affine, gen10, model11
from .hybrid_native import require

ROUTES = (*gen10.ROUTES, "model11")
ORDER_ERROR = (
    "I cannot verify the ordered dimensions. Name each feature and give its dimension separately."
)
NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
LIST = re.compile(
    rf"\b(width|length|diameter|height|depth)s\s+(?:are\s+|of\s+)?({NUMBER}(?:\s*(?:,\s*(?:and\s+)?|and\s+){NUMBER})+)\s*(?:mm)?\s*,?\s*respectively\b",
    re.I,
)


def check_order(text, request):
    """Verify simple ordered millimetre lists. Ask for explicit assignments otherwise."""
    count = len(re.findall(r"\brespectively\b", text, re.I))
    if not count:
        return
    matches = list(LIST.finditer(text))
    require(
        len(matches) == count
        and re.search(r"\bmm\b", text, re.I)
        and not re.search(r'\b(?:cm|inch|inches|in)\b|"', text, re.I),
        ORDER_ERROR,
    )
    values = affine.expand_parameters(request)
    for match in matches:
        field = match[1].lower()
        if field == "depth":
            field = "recess"
        expected = [float(v) for v in re.findall(NUMBER, match[2])]
        keys = [f[field] for f in request["features"] if field in f]
        require(
            all(isinstance(k, str) and k in values for k in keys)
            and [values[k] for k in keys] == expected,
            ORDER_ERROR,
        )


def replay(candidate):
    if candidate["route"] == "model11":
        return model11.replay(candidate)
    return gen10.replay(candidate)


class Parser(gen10.Parser):
    whole_routes = (*gen10.Parser.whole_routes, "model11")

    def __init__(self, *, long_weights=model11.WEIGHTS, **kwargs):
        super().__init__(**kwargs)
        self.long_weights = long_weights

    @staticmethod
    def longer(text, path, label):
        if not model11.eligible(text):
            return None
        candidate = model11.predict(text, path)
        candidate["trace"].update(interpreted_text=text, checkpoint_role=label)
        candidate["source"] += " (" + label + ")"
        candidate["warnings"].append(
            "Check the feature count, order and source of every shared dimension before export."
        )
        return candidate

    def decoders(self):
        previous = super().decoders() if self.include_previous else []
        readers = [
            ("long reader", lambda text: self.longer(text, self.long_weights, "long checkpoint"))
        ]
        if self.include_previous and self.long_weights != model11.SMALL:
            readers.append(
                (
                    "compact long reader",
                    lambda text: self.longer(text, model11.SMALL, "compact checkpoint"),
                )
            )
        return [*previous, *readers]

    def inspect(self, prompt):
        result = super().inspect(prompt)
        for item in [result, *result["candidates"]]:
            check_order(prompt, item["request"])
            item["mode"] = "gen11" if self.include_previous else "gen11-whole"
            if item["route"] == "model11":
                require(replay(item) == item["request"], "Long program failed replay.")
        return result


def load(**kwargs):
    return Parser(**kwargs)
