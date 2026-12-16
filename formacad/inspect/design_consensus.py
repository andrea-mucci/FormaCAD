"""Offline agreement and independent clause checks. Never infer or repair a value."""

from dataclasses import dataclass, replace
import hashlib
import math
from statistics import multimode

from formacad.data import private_io
from formacad.inspect import design_language as language, design_review
from formacad.models import design_text as text

SEEDS = (6700, 6701, 6702)
BINDING_SEEDS = (6800, 6801, 6802)
RELATION_SEEDS = (6900, 6901, 6902)
SCOPE_SEEDS = (7000, 7001, 7002)
GROUNDING_SEEDS = (7100, 7101, 7102)
RETENTION_SEEDS = GROUNDING_SEEDS
SUBWORD_SEEDS = GROUNDING_SEEDS
AMENDMENT_SEEDS = (7200, 7201, 7202)
LEVELS = (0.8, 0.9, 0.95, 0.99, 0.999)
# These are presentation and engineering terms from earlier development panels.
# Words outside the training vocabulary and both reviewed lists still trigger a question.
_TERMS = frozenset(
    """start begin finish lay draw drawing cad specification specs
    requested specified dimensions extent individual measures measured
    nominal alone share match sits sit stand parts part adjoining adjacent spanning
    vertical common opposite annular cylinder surrounding plain slab offsets locate
    sheet notes order list layout listed dimension right
    respectively marked stated please give should want need item design build dimensioned
    subject sketch project prototype sizes must case like
    according repeat times total separately breadth * • — – : ; / | =""".split()
)
_EXCLUSIONS = {
    ("no", "corner", "holes"): ("plate", "drill"),
    ("no", "central", "pocket"): ("plate", "pocket"),
    ("no", "spiral", "ribs"): ("planter", "spiral"),
    ("no", "drain", "holes"): ("planter", "drain"),
    ("no", "saucer"): ("planter", "saucer"),
    ("no", "spacer"): ("shaft", "spacer"),
}
_END = {",", ";", ".", "!", "?", "and", "then", "•", "—", "|", "/"}
_REJECT = frozenset(
    """vs rounded groove knurled engraved interference press
   incompatible eccentric inward inwards angled off notches clip boss snap bevel
   milling milled knurling tab chamfered grooves threads radius radiused taper
   flathead countersunk""".split()
)


def _positive(request, program):
    """Mask a complete supported exclusion *only* for the intent cross-check.

    Numeric positions remain unchanged. Other mentions of the same feature stay
    visible, so contradictory instructions still trigger review.
    """
    tokens = list(request.tokens)
    for i, word in enumerate(tokens):
        if word != "no":
            continue
        for phrase, (family, op) in _EXCLUSIONS.items():
            end = i + len(phrase)
            if (
                tuple(tokens[i:end]) == phrase
                and family == program.ops[0]
                and op not in program.ops
                and (i == 0 or tokens[i - 1] in _END)
                and (end == len(tokens) or tokens[end] in _END)
            ):
                tokens[i:end] = [";"] * len(phrase)
                break
        else:
            return None
    if program.ops[0] == "plate":
        tokens = ["width" if w == "breadth" else w for w in tokens]
    return replace(request, tokens=tuple(tokens))


@dataclass(frozen=True, kw_only=True)
class ShaftDiagnostic:
    """Offline counterfactuals only. No decide() or release policy accepts these flags."""

    skip_insertion: bool = False
    skip_fit: bool = False


def _clause_error(request, program, *, diagnostic=ShaftDiagnostic()):
    """Veto contradictory explicit drawing labels independently of network confidence."""
    values = program.values
    family = program.ops[0]
    words = set(request.tokens)
    if words & _REJECT or "either <number>" in " ".join(request.tokens):
        return "unsupported-feature"
    if "clearance" in values and not diagnostic.skip_fit:
        # A sleeve fit uses a diameter difference. A saucer uses a per-side gap.
        # A radial *wall* may coexist with a diametral fit in the same design.
        phrase = " ".join(request.tokens)
        if family in {"ring", "shaft"} and (
            any(f"radial {w}" in phrase for w in ("gap", "clearance", "play"))
            or any(t in phrase for t in ("per side", "each side", "either side", "radially"))
            or any(f"{w} radial" in phrase for w in ("gap", "clearance", "play"))
        ):
            return "check-fit"
        if family == "planter" and (
            words & {"diametral", "diametrical", "diametrally"}
            or any(f"diameter {w}" in phrase for w in ("gap", "clearance", "play"))
            or "on diameter" in phrase
        ):
            return "check-saucer"
    if family != "planter" and words & {
        "spiral",
        "ribs",
        "saucer",
        "drain",
        "drainage",
        "drains",
        "tray",
        "helical",
        "weep",
    }:
        return "unconfirmed-feature"
    if family != "plate" and words & {"pocket", "recess", "corner", "corners", "inset"}:
        return "unconfirmed-feature"
    if family in {"shaft", "ring"} and words & {"hole", "holes", "drill", "pockets"}:
        return "unconfirmed-feature"
    if family == "planter":
        if {"clockwise", "counterclockwise"} <= words:
            return "check-twist"
        if (
            "clockwise" in words
            and values.get("twist", 0) >= 0
            or "counterclockwise" in words
            and values.get("twist", 0) <= 0
        ):
            return "check-twist"
    for index, pos in enumerate(request.positions):
        tokens = request.tokens
        if pos + 1 >= len(tokens) or tokens[pos + 1] not in text.LENGTH_UNITS:
            continue
        start = stop = pos
        while start and tokens[start - 1] not in _END:
            start -= 1
        while stop < len(tokens) and tokens[stop] not in _END:
            stop += 1
        clause = tokens[start:stop]
        if clause.count(text.SPECIAL[2]) != 1:
            continue
        labels = set(clause)
        key = None
        if family == "shaft":
            bush = labels & {"bush", "bushing", "bushes", "bushings"}
            if "barrel" in labels or "barrels" in labels or "insertion" in labels:
                key = "height"
            elif "flange" in labels or "flanges" in labels:
                if labels & {"thickness", "thick", "gauge"}:
                    key = "flange"
            elif labels & {"wall", "walls", "shell"}:
                if "housing" in labels and not bush:
                    key = "shell"
                elif bush and "housing" not in labels:
                    key = "wall"
            elif labels & {"length", "long", "span", "oal"}:
                if "housing" in labels and not bush:
                    key = "span"
                elif "shaft" in labels and not bush:
                    key = "length"
        if family == "ring" and not labels & {"clearance", "tolerance", "play", "gap", "tol"}:
            if "od" in labels:
                key = "diameter"
            elif "id" in labels:
                key = "bore"
        if diagnostic.skip_insertion and key == "height":
            continue
        if key and text.copy_number(request, index, key) != values[key]:
            return "check-" + key
    return None


def guard(request, proposal, vocabulary, *, threshold=0.95, diagnostic=ShaftDiagnostic()):
    if not proposal.program:
        return proposal
    intent = _positive(request, proposal.program)
    if not intent:
        return text.Proposal(None, "unconfirmed-feature")
    if proposal.program.ops[0] != "shaft":
        diagnostic = ShaftDiagnostic()
    issue = _clause_error(intent, proposal.program, diagnostic=diagnostic)
    if issue:
        return text.Proposal(None, issue)
    checked = design_review.guard(
        intent, proposal, set(vocabulary) | _TERMS, threshold=threshold, extended=True
    )
    final = language.confirm_intent(intent, checked)
    if diagnostic.skip_fit and final.reason == "check-fit":
        return checked
    return final


def vote(eligible, *, votes, threshold):
    """Require the same whole program. Never vote on individual fields."""
    if len(eligible) != 3 or votes not in (2, 3) or not math.isfinite(threshold):
        raise ValueError("invalid review policy")
    valid = [p for p in eligible if p.program and p.confidence >= threshold]
    for p in valid:
        scores = sorted((q.confidence for q in valid if q.program == p.program), reverse=True)
        if len(scores) >= votes:
            return replace(p, confidence=scores[votes - 1])
    reasons = multimode(p.reason if not p.program else "uncertain" for p in eligible)
    reason = reasons[0] if not valid and len(reasons) == 1 else "disagreement"
    return text.Proposal(None, reason)


def decide(request, proposals, vocabulary, *, votes, threshold):
    checked = [guard(request, p, vocabulary, threshold=0) for p in proposals]
    return vote(checked, votes=votes, threshold=threshold)


def load(
    root,
    *,
    bindings=False,
    relations=False,
    scope=False,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    seeds = BINDING_SEEDS if bindings else SEEDS
    schema = text.BINDING_SCHEMA if bindings else text.CLAUSE_SCHEMA
    if relations or scope:
        seeds = SCOPE_SEEDS if scope else RELATION_SEEDS
        schema = text.RELATION_SCHEMA
    if sum((grounding, amendments, retention, subwords)) > 1:
        raise ValueError("select one checkpoint generation")
    if grounding or amendments or retention:
        seeds = RETENTION_SEEDS if retention else AMENDMENT_SEEDS if amendments else GROUNDING_SEEDS
        schema = text.GROUNDING_SCHEMA
    if subwords:
        seeds = SUBWORD_SEEDS
        schema = text.SUBWORD_SCHEMA
    policy = private_io.read_unique(root / "review.json")
    votes, threshold = policy["votes"], policy["threshold"]
    if (
        set(policy) != {"votes", "threshold", "checkpoints"}
        or type(votes) is not int
        or type(threshold) is not float
        or set(policy["checkpoints"]) != set(map(str, seeds))
        or (
            (bindings or relations or scope or grounding or amendments or retention or subwords)
            and votes != 3
        )
    ):
        raise ValueError("unexpected review metadata")
    if (votes, threshold) != (3, 1.01) and (votes not in (2, 3) or threshold not in LEVELS):
        raise ValueError("invalid policy")
    models = []
    vocab = training = None
    for seed in seeds:
        path = root / f"{seed}.pt"
        model, meta = text.restore(path)
        if (
            meta["schema"] != schema
            or meta["metrics"]["seed"] != seed
            or (
                (grounding or amendments or retention or subwords)
                and meta["metrics"].get("span_weight") != 0.4
            )
            or meta["metrics"].get("tokenizer") != ("pieces" if subwords else None)
            or meta["metrics"].get("focus_weight") != (0.15 if retention else None)
            or policy["checkpoints"][str(seed)] != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError("model binding failed")
        if models and (meta["vocab"] != vocab or meta["metrics"]["training"] != training):
            raise ValueError("mixed releases")
        models.append(model)
        vocab, training = meta["vocab"], meta["metrics"]["training"]
    return models, vocab, policy
