"""Conservative CAD wording and notation normalization, preserving mention order."""

import re

WORDS = [
    (r"millimet(?:er|re)s?", "mm"),
    (r"centimet(?:er|re)s?", "cm"),
    (r"inch(?:es)?\b", "in"),
    (r"dia\b[.]?(?=\s*[:=]?\s*\d)", "diameter "),
    (r"thru\b", "through"),
    (r"counter[- ]bored\b", "counterbored"),
    (r"counter[- ]sink\b", "countersink"),
    (r"counter[- ]bore\b", "counterbore"),
    (r"through[- ]bore\b", "through hole"),
    (r"blind[- ]bore\b", "blind pocket"),
    (r"oblong opening\b", "slot"),
    (r"round (?:post|pad|protrusion)\b", "round boss"),
    (r"cylindrical (?:post|projection|pad)\b", "round boss"),
    (r"baseplate\b", "plate"),
    (r"blank\b", "plate"),
    (r"stock plate\b", "plate"),
    (r"overall width\b", "width"),
    (r"overall depth\b", "depth"),
    (r"gauge\b", "thickness"),
    (r"measured from the (left|right|top|bottom) edge\b", r"from the \1 edge"),
    (r"centred\b", "centered"),
    (r"centre\b", "center"),
]
SIZE = r"(\d+(?:\.\d+)?)"
TRIPLE = re.compile(
    r"(?<![\w.+-])"
    + SIZE
    + r"\s*(?:x|by)\s*"
    + SIZE
    + r"\s*(?:x|by)\s*"
    + SIZE
    + r"\s*(mm|cm|in)\b",
    re.I,
)


def normalize(text):
    text = text.translate(
        str.maketrans(
            {
                "×": "x",
                "−": "-",
                "Ø": " diameter ",
                "ø": " diameter ",
                "⌀": " diameter ",
                "–": "-",
                "’": "'",
            }
        )
    )
    text = text.strip()
    text = re.sub(
        r"\s*\n+\s*(?:[-*]\s+)?",
        lambda m: " " if text[: m.start()].rstrip().endswith((".", ";", ",")) else ". ",
        text.strip(),
    )
    for pattern, replacement in WORDS:
        text = re.sub(r"\b" + pattern, replacement, text, flags=re.I)

    def stock(m):
        w, d, t, u = m.groups()
        return f"width {w} {u}, depth {d} {u}, thickness {t} {u}"

    # Only infer shared units on a stock clause.
    return "".join(
        TRIPLE.sub(stock, s) if re.search(r"\b(plate|base|stock|slab)\b", s, re.I) else s
        for s in re.split(r"([;]|\.(?!\d))", text)
    )
