"""Auditable retry for compound instructions, named dimensions and shop terminology.

Only rewrite an entire relationship when its direction and named drivers are explicit.
No nominal measurement is inferred from geometry.
"""

import re
from . import gen, wording2

F = r"feature [1-9]\d*"
D = r"(?:diameter|height|length|width|side|recess|x|y)"
ROLE = rf"(?:{F} {D}|(?:the )?(?:recess depth|{D}) of {F})"


def field(text):
    text = text.removeprefix("the ").replace("recess depth", "recess")
    return " ".join(reversed(text.split(" of ")))


def relationship(sentence):
    s = " ".join(sentence.lower().split())
    # Equalities with one explicitly named driving feature.
    rules = [
        (
            rf"(?:make|keep) (?:the )?({ROLE}) (?:match|identical to|equal to|the same as) ({ROLE})(?: even after resizing)?",
            lambda m: f"Link {field(m[1])} to {field(m[2])}",
        ),
        (
            rf"(?:have|let) ({F}) (?:use|take|reuse) (?:the )?(?:hole |boss )?({D}) from ({F})",
            lambda m: f"Link {m[1]} {m[2]} to {m[3]} {m[2]}",
        ),
        (
            rf"size the opening on ({F}) by reusing the diameter dimension from ({F})",
            lambda m: f"Link {m[1]} diameter to {m[2]} diameter",
        ),
        (
            rf"({F}) sets the ({D}) and ({F}) takes its \2 from there",
            lambda m: f"Link {m[3]} {m[2]} to {m[1]} {m[2]}",
        ),
        (
            rf"(?:i want )?({F}) and ({F}) to share (?:a |the )?({D}), driven by (\1|\2)",
            lambda m: f"Link {m[2] if m[4] == m[1] else m[1]} {m[3]} to {m[4]} {m[3]}",
        ),
    ]
    parent = [
        rf"(?:give|make) ({F}) a (?:recess|pocket) as deep as (?:its|the) (?:parent|supporting boss|boss) is tall",
        rf"(?:have|let) ({F}) take its (?:pocket |recess )?depth from the height of (?:the|its) (?:parent|boss)",
        rf"for ({F}) make the (?:pocket |recess )?depth (?:track|match|equal) the (?:full )?parent height",
        rf"keep the (?:pocket |recess )?depth of ({F}) equal to (?:however high its parent stands above the plate|its parent height)",
        rf"keep the bottom of the pocket in ({F}) flush with the base of its boss by using the boss height for its depth",
    ]
    for pattern, render in rules:
        if m := re.fullmatch(pattern, s):
            return render(m)
    for pattern in parent:
        if m := re.fullmatch(pattern, s):
            return f"Link {m[1]} recess to parent height"
    if m := re.fullmatch(rf"for ({ROLE}), add ({ROLE}) to ({ROLE})", s):
        return f"Set {field(m[1])} to the sum of {field(m[2])} and {field(m[3])}"
    if m := re.fullmatch(
        rf"({ROLE}) should be the (sum|total|average) of ({ROLE}(?:(?:, | and ){ROLE})+)", s
    ):
        sources = re.sub(ROLE, lambda x: field(x[0]), m[3])
        if m[2] == "average":
            return f"Set {field(m[1])} to the average of {sources}"
        terms = re.split(r", | and ", sources)
        return f"Set {field(m[1])} to " + " plus ".join(terms)
    return sentence


JOIN = re.compile(
    r"(?:,\s*|\s+(?:and |then |with )|,\s*(?:then |followed by |and ))(?:a |an )(?=(?:through hole|round boss|blind round pocket|square through opening|(?:horizontal|vertical) through slot)\b)",
    re.I,
)
ALIASES = [
    (
        r"boss that sticks out the (least|most)\b",
        lambda m: ("shortest" if m[1].lower() == "least" else "tallest") + " boss",
    ),
    (r"rectangular (window|cutout|opening) all the way through\b", r"rectangular through \1"),
    (
        r"(underside|topside) (?:outer |outside )?(rim|perimeter|edges)\b",
        lambda m: ("bottom" if m[1].lower() == "underside" else "top") + " " + m[2],
    ),
    (r"round off\b", "fillet"),
    (r"put (?:a |an )?(?=\d+(?:\.\d+)?\s*(?:mm|cm|in)\s+(?:chamfer|fillet)\b)", "apply a "),
    (r"make a (?:row|column) from (?=feature \d+ along [xy]\b)", "repeat "),
    (r"(instances|positions) (?:altogether|in total) with (?:a )?pitch\b", r"\1, pitch"),
]


def normalize(prompt):
    if re.search(r"\b(?:not|never|unless|except|without|instead|neither)\b|n['’]t\b", prompt, re.I):
        return prompt
    text = wording2.normalize(prompt)
    for pattern, replacement in ALIASES:
        text = re.sub(r"\b" + pattern, replacement, text, flags=re.I)
    text = JOIN.sub(". ", text)
    parts = [relationship(s.strip()) for s in gen.SENTENCE.split(text.rstrip("."))]
    return ". ".join(parts) + ("." if text.endswith(".") else "")
