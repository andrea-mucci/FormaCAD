"""Last veto on fit conventions, independent of how a proposal was obtained."""

import re
from fractions import Fraction

from .spec import TERM, require

# Conjunctions within the bore/keyway owner must not split an assignment.
BOUNDARY = re.compile(r",|\b(?:with|while|and)\b(?! (?:the )?(?:keyways?|bores?)\b)")
TOTAL = re.compile(
    r"\b(?:total|diametral|diametrical) (?:(?:shared|common|bore|bores|and|the|keyway|keyways|fit) )*"
    r"(?:clearances?|gaps?|allowances?|play)\b"
)
SIDE = re.compile(r"\b(?:per side|each side|radial (?:clearance|gap))\b")


def proof(result):
    """Return the source of the convention. No geometry or majority vote can supply it."""
    evidence = result["evidence"]["gap"]
    confirmed = result["coverage"].get("basis_confirmation", {})
    if confirmed.get("field") == "gap":
        require(confirmed["choice"] in ("total", "per side"))
        require(confirmed["source"] == evidence["confirmed_by"])
        return dict(
            basis=confirmed["choice"], source="reply", sentence=confirmed["source"]["index"]
        )

    raw = evidence["clause"].lower()
    pos = evidence.get("offset")
    if pos is None:
        # Only a single, named equation can establish a basis without a literal.
        require(TERM.fullmatch(evidence["binding"]) and "backlash" not in raw)
        fragment = raw
    else:
        literal = evidence["literal"]
        require(raw[pos : pos + len(literal)] == literal)
        left, right = 0, len(raw)
        for match in BOUNDARY.finditer(raw):
            if match.end() <= pos:
                left = match.end()
            elif match.start() > pos:
                right = match.start()
                break
        fragment = raw[left:right]
    fragment = " ".join(fragment.replace("-", " ").split())
    total = bool(TOTAL.search(fragment)) or bool(
        re.fullmatch(r"(?:use |allow )?\d+(?:\.\d+)? *(?:mm|cm) (?:in )?total", fragment)
    )
    side = bool(SIDE.search(fragment))
    require(total != side and side == (evidence["basis"] == "per side"))
    if not TERM.fullmatch(evidence["binding"]):
        unit = evidence["unit"]
        require(unit in ("mm", "cm"))
        expected = Fraction(evidence["literal"]) * (10 if unit == "cm" else 1) * (2 if side else 1)
        require(Fraction(evidence["binding"]) == expected)
    return dict(
        basis="total" if total else "per side", source="clause", sentence=evidence["sentence"]
    )
