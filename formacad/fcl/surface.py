"""Diagnostic frame vetoes, after the frozen comparison. This code cannot grant approval."""

import re

from .ground import segment
from .spec import require

FACE = re.compile(
    r"\b(?:right|left|end|long|short|vertical|lateral|[xy]) (?:hand )?(?:end )?(?:faces?|surfaces?|sides?)\b"
    r"|\b(?:faces?|surfaces?) (?:on |at |to )?(?:the )?(?:right|left|end|[xy])\b"
    r"|\b(?:into|on|in|from|at) (?:the )?(?:right|left|end|middle face|side)\b"
)

DATUM = re.compile(
    r"\b(?:from|below|above|under|to) (?:the )?(?:stock |plate )?(?:middle|midpoint|midplane|cent(?:er|re))\b"
)

FITTING = re.compile(
    r"\bkeys? (?:(?:total|end|axial|face|radial|side|bore|shaft|diametral|running|fit|with) )*"
    r"(?:clearances?|play|allowances?|gaps?|length|height|depth)\b"
    r"|\b(?:clearance|play|allowance|gap) (?:of |for |on |at )?(?:the )?(?:square )?keys?\b"
)

BELOW = re.compile(
    r"\b(?:(?:viewed|as seen|seen|looking|view|look|watching) (?:up )?(?:at |from |toward |towards )?"
    r"(?:the )?(?:foot|base|below|floor|bottom|underside)"
    r"|(?:bottom|base|floor|foot) view|from (?:the )?(?:bottom|base|foot) looking up"
    r"|per (?:flute|rib|band|cycle))\b"
)


def inspect(text, family, reply_for=""):
    for p in segment(text):
        s = re.sub(r"[\s-]+", " ", p.quote.lower())
        if family == "plate":
            require(not FACE.search(s))
            if reply_for == "depth" or re.search(r"\b(?:depth|deep|plunge|descend|sink)\b", s):
                require(not DATUM.search(s))
                for clause in re.split(r",|\band\b|\bwith\b", s):
                    if reply_for == "depth" or re.search(
                        r"\b(?:depth|deep|plunge|descend|sink)\b", clause
                    ):
                        require(not re.search(r"\b[xy]\b", clause))
        elif family in ("spindle", "transmission"):
            require(not FITTING.search(s))
            if reply_for == "key":
                require(
                    not re.search(
                        r"\b(?:clearance|gap|play|allowance|end|axial|length|depth|height)\b",
                        s,
                    )
                )
        elif family in ("ornament", "vase"):
            require(not BELOW.search(s))
