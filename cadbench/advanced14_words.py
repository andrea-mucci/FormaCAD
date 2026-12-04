"""Supported surface vocabulary, shared by the generator and ambiguity checks."""

EDGES = ("left", "right", "bottom", "top")
NAMES = {
    "counterbore": ["counterbore", "counterbored hole", "stepped hole"],
    "countersink": ["countersink", "countersunk hole", "tapered head hole"],
    "bored_boss": ["bored boss", "through standoff", "drilled post"],
    "recessed_boss": ["recessed boss", "blind standoff", "recessed post"],
    "slot_x": ["horizontal slot", "slot along x", "x slot"],
    "slot_y": ["vertical slot", "slot along y", "y slot"],
    "hole": ["hole", "through hole", "round hole"],
    "pocket": ["pocket", "round pocket", "blind pocket"],
    "boss": ["boss", "solid post", "round boss"],
    "rectangle": ["window", "rectangular opening", "rectangular window"],
}
WORDS = {
    "x": ["x", "x coordinate"],
    "y": ["y", "y coordinate"],
    "diameter": ["diameter", "dia", "outside diameter"],
    "height": ["height", "high", "tall"],
    "bore": ["bore", "bore diameter", "inner diameter"],
    "mouth": ["mouth", "mouth diameter", "head diameter"],
    "recess": ["recess", "depth", "deep"],
    "length": ["length", "long"],
    "width": ["width", "wide"],
    "count_x": ["columns", "x count"],
    "count_y": ["rows", "y count"],
    "pitch_x": ["x spacing", "x pitch", "column spacing"],
    "pitch_y": ["y spacing", "y pitch", "row spacing"],
    **{k: [f"from {k}", f"from the {k} edge", f"{k} inset"] for k in EDGES},
}

# Reject fragments combining incompatible cues, e.g. "x y 20". These
# unlabelled phrase inventories constrain input but never select output roles.
FILL = set("a the of is number".split())
VERBS = set("add use make cut place drill".split())


def signature(words):
    return tuple(sorted(w for w in words if w not in FILL))


NOUN = {signature(s.split()) for forms in NAMES.values() for s in forms}
FIELD = {signature(s.split()) for forms in WORDS.values() for s in forms} | {
    ("pilot",),
    ("diameter", "pilot"),
}
