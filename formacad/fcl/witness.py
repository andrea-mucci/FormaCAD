"""Conservative source checks. These are vetoes, never proof of English entailment."""

import re

ROLES = {
    "length": r"length|long|x|longer",
    "width": r"width|wide|y|shorter",
    "thickness": r"thickness|thick|stock|z|gauge",
    "diameter": r"diameter|dia|ø|⌀|across|wide",
    "depth": r"depth|deep|down|descends?|sink",
    "driver": r"driver|driving|input|pinion|motor",
    "driven": r"driven|output|follower",
    "module": r"module|modulus|mod",
    "face": r"face|faces|width|wide|axial|length|long",
    "bore": r"bores?|bored|holes?",
    "shaft": r"shafts?|axles?|arbors?|arbour",
    "backlash": r"backlash|play",
    "foot": r"foot|base|bottom",
    "waist": r"waist|narrowest|midsection",
    "shoulder": r"shoulder|widest",
    "mouth": r"mouth|rim|lip|opening",
    "height": r"height|high|tall|tallness",
    "lower": r"lower|below|bottom|floor|base",
    "upper": r"upper|above|rim|top|lip",
    "floor": r"floor|bottom|base",
    "flutes": r"flutes?|fluting|ribs?|grooves?",
    "amplitude": r"amplitude|excursion|relief|radial|projection",
    "twist": r"twist(?:ing|s|ed)?|ccw|rotation|rotate|turn|degrees?|°|counterclockwise|anticlockwise",
    "seat": r"journals?|seats?",
    "hub": r"hub",
    "key": r"key",
    "gap": r"gap|clearance|allowance",
    "wall": r"wall",
    "relief": r"relief",
    "swell": r"swell|bulge",
    "ribs": r"ribs?",
    "bands": r"bands?|cycles?",
}

WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def has(pattern, s):
    return re.search(r"(?<![a-z])(?:" + pattern + r")(?![a-z])", s.lower())
