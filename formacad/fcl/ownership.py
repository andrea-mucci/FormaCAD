"""Final review veto shared by the draft, reply and correction paths."""

import re

from .ground import segment
from .spec import require

GROUPS = {
    r"plates?|blanks?|pockets?|recess(?:es)?|stock": {"plate"},
    r"bores?|shafts?|axles?|arbors?": {"gears", "spindle", "transmission"},
    r"clips?|retainers?|transmissions?": {"transmission"},
    r"gears?|pinions?|wheels?|teeth|backlash|spur|modules?": {"transmission", "gears"},
    r"spindles?|journals?|hubs?": {"spindle"},
    r"key(?:s|ed|ways?)?|bearings?|seats?": {"transmission", "spindle"},
    r"vases?|flutes?|fluting|fluted": {"vase"},
    r"ornament(?:s|al)?|ribs?|ribbed|woven|interlaced": {"ornament"},
    r"hollow|mouth|waist|rim|vessels?|bulge|bulging|walls?|swell|cavity": {
        "ornament",
        "vase",
    },
}

BAD_PLATE_OWNER = re.compile(
    r"\b(?:pocket|recess|cut)(?:'s)?(?: (?:axial|overall|stock|plate|y|x|z|outside|outer|inside|inner|total|wall|floor|in|along))? (?:width|length|wide|long|height|thickness|thick)\b"
    r"|\b(?:width|length|height|thickness) (?:of|on|across|at|for) (?:the |that |this |my |a )?(?:circular |round |blind )*(?:pocket|recess|cut)\b"
    r"|\b(?:plate|blank|stock)(?:'s)? (?:radius|diameter|depth|deep)\b"
    r"|\b(?:depth|diameter|radius) (?:of|for) (?:the |that |this |my |a )?(?:plate|blank|stock)\b"
)


def check(family, text, reply_field=""):
    for p in segment(text):
        s = re.sub(r"[\s,:-]+", " ", p.quote.lower().replace("’", "'"))
        for words, allowed in GROUPS.items():
            require(family in allowed or not re.search(r"\b(?:" + words + r")\b", s))
        if family == "plate":
            require(not BAD_PLATE_OWNER.search(s))
            if reply_field in ("width", "length", "thickness"):
                require(
                    not re.search(r"\b(?:cut|recess|pocket|floor|diameter|radius|deep|depth)\b", s)
                )
            elif reply_field:
                require(
                    not re.search(
                        r"\b(?:stock|plate|blank|thick|thickness|length|width|wide|long|[xyz])\b",
                        s,
                    )
                )
