"""Conservative scope and component checks for reviewed text drafts.

Verify the source of each competing axial measurement before disambiguating
labels on a private copy. Nothing here assigns numbers, changes operations or
fills in omissions. The existing fit, quantity, ownership and CAD checks follow.
"""

from dataclasses import replace
import re

from formacad.inspect import design_binding_review as bindings
from formacad.inspect import design_consensus, design_relations
from formacad.models import design_text as text


# Keep the network vocabulary and unknown-token accounting unchanged. Permit a
# small number of presentation words in review, never arbitrary unseen nouns.
_TERMS = frozenset(
    """assembly assemblies pieces centrally opposing overhangs spans finished centres
    windowsill thicknesses turning outermost widest point spare escape""".split()
)
# Familiarity is insufficient evidence of support. In particular, terms present
# in negative training examples can appear in the model's vocabulary.
_UNSUPPORTED = frozenset(
    """additional extra another second third duplicate duplicated double doubled
    unequal asymmetric asymmetrical removable rolled
    collars cutouts channels channel grooves slots studs sockets pads perforated
    shafts spacers housings seats rings saucers trays pockets bosses""".split()
)
_OTHER_FAMILY = {
    "plate": {"ring", "seat", "bush", "planter", "pot", "flowerpot", "housing", "sleeve", "hollow"},
    "ring": {"plate", "planter", "pot", "flowerpot", "housing", "spacer"},
    "shaft": {
        "ring",
        "plate",
        "planter",
        "pot",
        "flowerpot",
        "tray",
        "dish",
        "foot",
        "pad",
        "hollow",
    },
    "planter": {"plate", "seat", "housing", "sleeve"},
}
# A compatible number of dimensions alone cannot authorize an optional feature.
_EVIDENCE = {
    "drill": {"hole", "holes", "bores", "drill", "drilling"},
    "pocket": {"pocket", "recess", "depression", "well"},
    "spiral": {"spiral", "spirals", "helical", "ribs", "rib", "fluting", "helix", "ridges"},
    "drain": {"drainage", "drains", "drain", "holes", "weep", "outlets"},
    "saucer": {"saucer", "tray", "dish", "pan"},
}
# Location and cardinality matter even if a program contains the named feature.
_PLACEMENT = {
    "shaft": re.compile(
        r"\b(?:inwards?|interior flanges?|internal flanges?|flanges? (?:face|facing) "
        r"(?:each other|inside)|(?:one|same) end only|(?:only one|single|three) (?:flanged )?bush(?:es|ings?)?"
        r"|(?:flange|ring) (?:on|around) (?:the )?shaft|(?:add|attach) a (?:casing|housing)"
        r"|(?:add|attach) a (?:flanged )?bush(?:ing)?(?! (?:(?:at|on) each|per) end)"
        r"|(?:flat|support|mounting|pedestal) (?:base|feet|plate)|cross bore|(?:add|cut) a flat)\b"
    ),
    "planter": re.compile(
        r"\b(?:(?:inside|internal|inner) (?:spiral |helical )?ribs?"
        r"|ribs? (?:on (?:the )?)?(?:inside|internally)"
        r"|(?:side|wall|central|centre|center) (?:drains?|holes?|outlets?)"
        r"|(?:drains?|holes?) (?:through|in|on) (?:the )?(?:side|sides|wall|walls|saucer)"
        r"|(?:raised|thick|rounded|rolled) (?:lip|rim)"
        r"|ring(?! of (?:evenly spaced )?(?:drains|holes|drain holes|drainage holes)\b))\b"
    ),
    "plate": re.compile(
        r"\b(?:(?:centre|center|middle|central|blind) (?:through )?(?:holes?|bores?)"
        r"|(?:holes?|bores?) (?:at|through|in) (?:the )?(?:centre|center|middle)"
        r"|(?:bottom|underside|corner) (?:pocket|recess)|(?:pocket|recess) (?:on|in) (?:the )?bottom"
        r"|(?:underneath|underside))\b"
    ),
    "ring": re.compile(r"\b(?:non flush|side by side|(?:above|below) (?:the )?(?:seat|ring))\b"),
}


def _scope_error(request, program):
    words = set(request.tokens)
    family = program.ops[0]
    phrase = " ".join(request.tokens).replace(" - ", " ")
    if words & (_UNSUPPORTED | _OTHER_FAMILY[family]) or _PLACEMENT[family].search(phrase):
        return "unsupported-feature"
    if any(op in program.ops and not words & cues for op, cues in _EVIDENCE.items()):
        return "unconfirmed-feature"
    if "decoration" in words and (
        family != "planter"
        or request.tokens.count("decoration") != 1
        or not re.search(r"\b(?:diameter|od) before decoration\b", phrase)
    ):
        return "unsupported-feature"
    if "fill" in words and (
        "spacer" not in program.ops
        or request.tokens.count("fill") != 1
        or not re.search(
            r"\bfill (?:the )?(?:space|gap) between (?:the )?(?:bushes|bushings)\b", phrase
        )
    ):
        return "unsupported-feature"
    if family == "shaft" and request.tokens.count("spacer") > 1:
        return "unconfirmed-feature"
    return None


_AXIAL = frozenset({"length", "long", "span", "spans", "oal", "depth", "height"})
_HOUSING = frozenset({"housing", "casing", "tube"})
_EMBEDDED = re.compile(
    r"(?:(?:use|set) )?(?:(?:the|for|for the) )?(?:axial )?"
    r"(?:length of (?:(?:each|the|one) )?bush(?:ing)?|(?:each )?bush(?:ing)? length) "
    r"(?:inside|within) (?:the )?(?:housing|casing|tube)"
    r"(?: (?:=|:|is|of|to|should be))?"
)
_EXTENSION = re.compile(
    r"(?:(?:each|the) )?bush(?:ing)? (?:extends|reaches) into (?:the )?(?:housing|casing|tube)"
)


def _axial_source(clause):
    """Classify a single axial label independently of magnitude or prediction."""
    words = set(clause)
    if words & (bindings._WALL | bindings._GAP | bindings._TOL):
        return None
    bush = words & design_relations._SLEEVE
    housing = words & _HOUSING
    if bush and housing and _EXTENSION.fullmatch(" ".join(clause)):
        return "embedded"
    insertion = words & {"insertion", "penetration"}
    if not (words & (_AXIAL | design_relations._BARREL) or insertion):
        return None
    if words & {"flange", "flanges"} and not words & {"excluding", "without"}:
        return "ambiguous"
    if words & {"shaft", "rod", "spacer"}:
        return "ambiguous" if bush or housing or insertion else None
    if insertion and housing and not bush:
        return "ambiguous"
    if insertion or words & design_relations._BARREL:
        return "height"
    if bush:
        if words & {"excluding", "without"} and "flange" in words:
            return "height"
        if housing and _EMBEDDED.fullmatch(" ".join(clause)):
            return "embedded"
        # A bushing's overall length could include the flange.
        return "ambiguous"
    if housing or words & {"span", "spans"}:
        return "span"
    return None


def _shaft(request, program, *, skip_insertion=False):
    """Each span and insertion needs its own clause with a labelled length."""
    tokens = list(request.tokens)
    found = set()
    for start, end in bindings._clauses(request.tokens):
        indices = [i for i, pos in enumerate(request.positions) if start <= pos < end]
        if len(indices) != 1:
            continue
        i = indices[0]
        pos = request.positions[i]
        if pos + 1 >= end or tokens[pos + 1] not in text.LENGTH_UNITS:
            continue
        source = _axial_source(request.tokens[start:pos] + request.tokens[pos + 2 : end])
        if not source:
            continue
        if source == "ambiguous":
            if skip_insertion:
                continue
            return None
        if source == "embedded":
            # "Length of each bush inside the housing" is barrel depth.
            # Both earlier reviewers test insertion before housing length.
            label = next(
                j for j in range(start, end) if tokens[j] in {"length", "extends", "reaches"}
            )
            tokens[label] = "insertion"
            source = "height"
        if skip_insertion and source == "height":
            continue
        if source in found or text.copy_number(request, i, source) != program.values[source]:
            return None
        found.add(source)
    if "span" not in found or ("height" not in found and not skip_insertion):
        return None
    # Casing is a housing only in an explicitly described shaft assembly.
    return replace(request, tokens=tuple("housing" if w == "casing" else w for w in tokens))


def guard(
    request, proposal, vocabulary, *, threshold=0.95, diagnostic=design_consensus.ShaftDiagnostic()
):
    """Veto an unsupported request, an ambiguous drawing or an inconsistent graph."""
    program = proposal.program
    if not program:
        return proposal
    problem = _scope_error(request, program)
    if problem:
        return text.Proposal(None, problem)
    if program.ops[0] == "shaft":
        request = _shaft(request, program, skip_insertion=diagnostic.skip_insertion)
        if request is None:
            return text.Proposal(None, "check-height")
    terms = set(vocabulary) | _TERMS | {"decoration", "before", "fill", "insertion", "housing"}
    return design_relations.guard(
        request, proposal, terms, threshold=threshold, diagnostic=diagnostic
    )


def decide(request, proposals, vocabulary, *, votes, threshold):
    eligible = [guard(request, p, vocabulary, threshold=0) for p in proposals]
    return design_consensus.vote(eligible, votes=votes, threshold=threshold)
