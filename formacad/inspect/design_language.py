"""Conservative cross-checks for the expanded text decoder, independent of weights.

This layer can withhold a proposal. It cannot change a feature or a dimension.
"""

from formacad.models import design_text as text

# Permit unfamiliar function words and polite filler, never arbitrary feature names.
_FILLER = frozenset(
    """hello hi thanks thank kindly many appreciate perhaps wondering help able
    make create design model request generate provide prepare specify build draft set
    could should would may will shall must please need needs want like prefer looking
    be being been has have having had am is was are were its it these those my our
    us me your mine yours their them they this here there so as follows following
    dimensions measurements values sizes given using use at on for per with along
    by in out of from to into and the a an exactly only then plus finally overall
    each both equally same together around between about very also quite just simple
    tall high long wide thick deep length width height thickness depth diameter
    side sides span centre center centred centered end ends bottom top outer inner
    outside inside axially vertically horizontally across direction axis axes
    millimetre millimetres millimeter millimeters centimetre centimetres centimeter
    centimeters degree degrees ° ! ( ) [ ] – ’ &""".split()
)
_UNSUPPORTED = frozenset(
    """bevel beveled chamfer dovetail keyway tabs notched notch thread threaded
    threads emboss engrave serial logo hexagon hexagonal handle hinge hinged hinges
    stud square lid cover slot slotted insert fillet countersink countersunk gear
    taper tapered teeth roundover rivet knurl counterbore cutout studs
    no not omit except remove instead minus ignore or approximately roughly about
    inches inch ft rad radians""".split()
)
_AXES = {
    "length": {"l", "long", "length", "x"},
    "width": {"w", "wide", "width", "y"},
}
_STOP = {text.SPECIAL[2], ",", ".", ";", "?", "!", "|", "•", "and", "then", "/"}


def _axis_consistent(request, values):
    """Require independent local evidence for both axes, never assume X is longer."""
    bound = {}
    for i, pos in enumerate(request.positions):
        tokens = request.tokens
        if pos + 1 >= len(tokens) or tokens[pos + 1] not in text.LENGTH_UNITS:
            continue
        cues = set()
        for start, step in ((pos - 1, -1), (pos + 2, 1)):
            for offset in range(5):
                j = start + step * offset
                if not 0 <= j < len(tokens) or tokens[j] in _STOP:
                    break
                cues.update(name for name, labels in _AXES.items() if tokens[j] in labels)
        if not cues:
            continue
        if len(cues) != 1:
            return False
        axis = cues.pop()
        if axis in bound:
            return False
        bound[axis] = text.copy_number(request, i, axis)
    return all(bound.get(k) == values[k] for k in _AXES)


def fixed_quantity(program, request, i):
    """Only ignore explicit, correct fixed feature counts in known contexts."""
    following = request.tokens[request.positions[i] + 1 :][:5]
    value = request.numbers[i]
    if "drill" in program.ops:
        return (value == "4" and following[:2] in {("corner", "holes"), ("through", "holes")}) or (
            value == "1" and following[:2] == ("per", "corner")
        )
    if "shaft" in program.ops:
        if value == "1":
            return following[:3] in {("bushing", "per", "end"), ("bush", "per", "end")}
        if value == "2":
            nouns = [
                w for w in following if w not in {"identical", "flanged", "opposed", "matching"}
            ]
            return bool(nouns and nouns[0] in {"bushes", "bushings"})
    return False


def objection(request, program, vocabulary):
    words = set(request.tokens)
    phrase = " ".join(request.tokens)
    unknown = words.difference(vocabulary, _FILLER)
    if unknown:
        return "unfamiliar-language"
    if (
        words & _UNSUPPORTED
        or ("without" in words and "without flange" not in phrase)
        or "round every edge" in phrase
        or "round all" in phrase
    ):
        return "unsupported-feature"
    family = program.ops[0]
    features = {
        "plate": {
            "drill": {"hole", "holes", "bores", "drill", "inset"},
            "pocket": {"pocket", "recess", "depression", "depth"},
        },
        "planter": {
            "spiral": {"spiral", "ribs", "twist", "fluting", "helix", "helical"},
            "drain": {"drain", "drains", "drainage", "holes", "weep"},
            "saucer": {"tray", "saucer", "dish", "pan"},
        },
        "shaft": {"spacer": {"spacer"}},
        "ring": {},
    }
    for op, cues in features[family].items():
        if op not in program.ops and words & cues:
            return "unconfirmed-feature"
    if family == "plate" and not _axis_consistent(request, program.values):
        return "check-axes"
    if family == "shaft":
        if not (
            {"shaft", "housing"} <= words and words & {"bushing", "bushings", "bush", "bushes"}
        ):
            return "unconfirmed-feature"
        spacer = "spacer" in words or "distance sleeve" in phrase
        if spacer != ("spacer" in program.ops):
            return "unconfirmed-feature"
    return None


def confirm_intent(request, proposal):
    """Last CLI veto before export, including contradictions in otherwise known terms."""
    program = proposal.program
    if not program:
        return proposal
    words = request.tokens
    shaft_terms = {
        "bushing",
        "bushings",
        "bush",
        "bushes",
        "spacer",
        "flange",
        "flanges",
        "flanged",
        "shaft",
    }
    if "shaft" not in program.ops and shaft_terms.intersection(words):
        return text.Proposal(None, "unconfirmed-feature")
    for i, word in enumerate(words):
        if word == "without":
            # "Bushing length without flange" defines barrel length. A separate
            # exclusion anywhere else still needs confirmation.
            if not (
                "shaft" in program.ops
                and i >= 2
                and words[i - 2 : i + 2] == ("bushing", "length", "without", "flange")
            ):
                return text.Proposal(None, "unconfirmed-feature")
    if "tolerance" in program.values:
        # A multiset of lengths alone cannot attest the declared tolerance.
        stops = {",", ";", ".", "and", "|", "/", text.SPECIAL[2]}
        candidates = {"tolerance": set(), "clearance": set()}
        for index, pos in enumerate(request.positions):
            if pos + 1 >= len(words) or words[pos + 1] not in text.LENGTH_UNITS:
                continue
            labels = set()
            for start, step in ((pos - 1, -1), (pos + 2, 1)):
                for offset in range(7):
                    k = start + step * offset
                    if not 0 <= k < len(words) or words[k] in stops:
                        break
                    if words[k] in {"tolerance", "tol", "±"}:
                        labels.add("tolerance")
                    if words[k] in {"clearance", "gap", "play"}:
                        labels.add("clearance")
            for key in labels:
                candidates[key].add(text.copy_number(request, index, key))
        # Lists separated by a newline appear adjacent after tokenization.
        # A nearby label may therefore be for the *next* quantity.
        if any(values and program.values[key] not in values for key, values in candidates.items()):
            return text.Proposal(None, "check-fit")
    return proposal
