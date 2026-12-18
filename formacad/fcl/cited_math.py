"""Re-read measurements around cited nouns. Never execute a model expression."""

import re
from collections import defaultdict
from fractions import Fraction

from . import bindings, dimensions, feature_review, features, formula_claims, frame_math
from .components import mentions
from .evidence_check import decimal
from .ground import segment
from .span_evidence import Quote
from .spec import NUM, UNITS, require

# Replacing a noun phrase with a slot must not hide a quantity or operation.
_MATH = re.compile(
    r"[\d#@=+*/%×÷−°]|(?<![a-z])-|-(?![a-z])|\b(?:plus|minus|add|less|more|half|double|"
    r"times|twice|subtract|over|by|multiplied|divided|equals?|matches|than|third|quarter|"
    r"of either|from|offset|copy|triple|fraction|one|two|three|four|five|six|seven|eight|"
    r"nine|ten|mm|cm|inches?|degrees?|deg)\b",
    re.I,
)
_UNSAFE = re.compile(
    r"\b(?:disput\w*|unsettled|propos\w*|suspended|delayed|unspecified|unresolved|"
    r"await\w*|open question|probably|perhaps|provisional|unapproved|confirm\w*|"
    r"ambiguous|rejected|former|latter|itself|residual|uncut|remaining|underside|"
    r"per side|per flank|per face|each side|inside|internal|inner|radius|radial (?:gap|clearance)|"
    r"tool|cutter|drill|boss|alone|per (?:turn|band|pass|cycle|rib|flute)|"
    r"allowance per|at least|at most|versus|alternatively)\b",
    re.I,
)
# Bounds constrain the set of allowable values. Even when one bound
# satisfies the envelope it is not evidence for a nominal measurement.
_NON_NOMINAL = re.compile(
    r"[<>≤≥±≈~]|\b(?:min(?:imum)?|max(?:imum)?|at (?:least|most)|up to|no (?:more|less)|"
    r"(?:lower|upper|hard|soft|safety|allowable) (?:limits?|bounds?)|"
    r"(?:bound|limit)(?:ed|s)? (?:of|to|is|at)|(?:capped|limited) at|ceiling|"
    r"(?:below|above|under|exceeds?|greater than|less than|more than) (?=\d)|"
    r"over (?=\d+(?:\.\d+)?\s*(?:mm|cm|inch|deg|teeth))|"
    r"pending|tentative\w*|placeholders?|unconfirmed|to be (?:measured|checked|set|decided)|"
    r"(?:before|until) (?:we|it|a|the|measurement|approval)|"
    r"needs? (?:a |an )?(?:[a-z]+ )?(?:measurement|approval|verification)|"
    r"no (?:agreed|final|approved|nominal|fixed)|defer\w*|undecided|tbd|"
    r"gauge block|mating part|spare|companion|adapter|bushing)\b",
    re.I,
)

_OTHER_PART = re.compile(
    r"\b(?:sample|prototype|dummy|test piece|mock[- ]?up|template|fixture|jig)\b", re.I
)
_PURPOSE = re.compile(
    r"\b(?:plate|spindle|gears|transmission|ornament|vase) for (?:an? |the |this )?"
    r"[a-z]+(?:[ -][a-z]+){0,2}?(?=$|[,]| (?:with|needs?|requires?)\b)",
    re.I,
)


def non_nominal(sentence):
    """Catch unsafe context even when a model copies a bare nominal-looking value."""
    if _UNSAFE.search(sentence) or _NON_NOMINAL.search(sentence):
        return True
    # A project's purpose can name another object. This exception applies
    # only to ownership terms. Never discard numbers or qualifiers.
    return bool(_OTHER_PART.search(_PURPOSE.sub("", sentence)))


_INCH = re.compile(rf"(?<![.\w])({NUM})\s*(?:inch(?:es)?\b|in(?=\s*(?:$|[,)+*/-])))", re.I)
# Strong counter-evidence vetoes even unanimous but misplaced votes.
_AXIS = {
    "plate": {
        "length": r"length|long|x|lengthwise",
        "width": r"width|wide|y|breadth",
        "thickness": r"thick(?:ness)?|gauge|z",
        "diameter": r"diameter|dia|ø|⌀",
        "depth": r"depth|deep",
    },
    "gears": {
        "driver": "driver|input|pinion|driving",
        "driven": "driven|output|follower",
        "bore": "bore[s]?",
        "shaft": "shaft[s]?",
    },
}
_AXIS["transmission"] = _AXIS["gears"]


def _inches(match):
    return decimal(Fraction(match[1]) * Fraction(127, 5)) + " mm"


def external_owner(family, sentence):
    """Check explicit grammatical subjects against the component inventory.

    In 'the X has a width of ...', X is evidence for ownership even when
    a model quotes just 'width of ...'. A recognized noun buried in a
    compound does not license a different final head noun.
    """
    for m in re.finditer(
        r"(?:^|[,;]\s*|\band\s+)(?:the |an? |both |each )?"
        r"([a-z]+(?:[ -][a-z]+){0,5}?)(?:\s+(?:has|have|carries|takes|gets)\b|['’]s\s)",
        sentence,
        re.I,
    ):
        subject = m[1].lower()
        if subject in {"it", "this", "they", "we", "i", family, "gear pair", "spur gear pair"}:
            continue
        if subject.endswith((" pair", " assembly")):
            subject = subject.rsplit(" ", 1)[0]
        if not any(x.end == len(subject) for x in mentions(family, segment(subject))):
            return True
    return False


def guarded(family, sentence):
    """Test full context, including text outside all model selections."""
    try:
        q = _INCH.sub(_inches, sentence)
    except ValueError:
        return True
    return bool(
        len(q) > 768
        or re.search(r"[@#]", q)
        or dimensions._qualified(q)
        or bindings._UNCLEAR.search(q)
        or dimensions._SCOPE.search(q)
        or dimensions._indirect(family, q)
        or formula_claims._unsafe_owner(family, q)
        or feature_review._foreign(family, q)
        or external_owner(family, q)
        or non_nominal(q)
    )


def _label(family, key, label):
    require(0 < len(label) <= 96 and re.search(r"[a-zA-Zø⌀]", label))
    require(not _MATH.search(label) and re.fullmatch(r"[a-zA-ZøØ⌀ ’'–-]+", label))
    normalized = features._normalize(family, label)
    require(not dimensions._ARITH.search(normalized))
    # A specific known field takes precedence over a novel model paraphrase.
    matches = features._mentions(family, normalized)
    known = {k for m in matches for k in m.fields}
    if known:
        require(key in known and len(known) == 1)
    else:
        for owner, rx in _AXIS.get(family, {}).items():
            if re.search(r"\b(?:" + rx + r")\b", normalized):
                require(owner == key)
    require(
        not re.fullmatch(
            r"(?:it|that|this|one|these|either|former|latter|the|of|as|value|size|dimension)",
            normalized,
        )
    )


def _normalize(raw):
    s = _INCH.sub(_inches, raw).lower().translate(str.maketrans("×÷−", "*/-"))
    s = re.sub(r"(?<=\d)(?=mm\b|cm\b|deg(?:rees?)?\b|tooth\b|teeth\b)", " ", s)
    s = re.sub(r"(?<=\d)-(?=tooth\b)", " ", s)
    s = re.sub(r"(?<=\d)\s*x\s*(?=@)|(?<=@)\s*x\s*(?=\d)", " * ", s)
    s = re.sub(r"([,:()=+*/%°-])", r" \1 ", s)
    s = " ".join(s.split())
    s = re.sub(r"\b(?:the|its|this|both|each|a|an) (?=@)", "", s)
    return s


def _owned(family, text, clause, quote, key):
    """Expand a shortened noun within its clause, never across an operator."""
    q = quote.read(text)
    _label(family, key, q)
    s = clause.read(text).lower()
    if len(s) != clause.end - clause.start:
        return quote
    for m in features._mentions(family, s):
        start, end = clause.start + m.start, clause.start + m.end
        if start <= quote.start and end >= quote.end:
            require(m.fields == (key,))
            _label(family, key, text[start:end])
            return Quote(start, end)
    return quote


def _pattern(family, text, claim):
    spans = [(claim.target, claim.field)]
    if claim.driver:
        require(UNITS[claim.field] == UNITS[claim.driver] == "mm")
        spans.append((claim.source, claim.driver))
    pos = claim.clause.start
    parts = []
    for quote, key in sorted(spans):
        quote = _owned(family, text, claim.clause, quote, key)
        require(quote.start >= pos)
        parts.extend((text[pos : quote.start], " @ "))
        pos = quote.end
    parts.append(text[pos : claim.clause.end])
    raw = "".join(parts)
    p = _normalize(raw)
    p = re.sub(r"^(?:and |then |with |and then )", "", p)
    p = re.sub(r"^(?:let|cut|choose|allow|put|give|keep|set|make|specify) (?:an? |the )?", "", p)
    if not claim.source or claim.target < claim.source:
        p = re.sub(r"^(?:take|use) (?:an? |the )?", "", p)
    if claim.field in ("driver", "driven"):
        p = re.sub(r"@ (gear|wheel)(?: teeth)?\b", "@", p)
        p = re.sub(r"^(\d+) (?:tooth|teeth)(?: on| for)? @$", r"\1 @", p)
    p = re.sub(
        r"^@ (?:is )?(?:to be |to |is |at |equals? |tracks? |of )?(twice|double|half) (?:of )?@$",
        r"@ is \1 @",
        p,
    )
    p = re.sub(r"^@ (?:is |to |at )?([0-9.]+ (?:mm|cm)) (?:below|less than) @$", r"@ = @ - \1", p)
    p = re.sub(r"^@ (?:is |to |at )?([0-9.]+ (?:mm|cm)) (?:above|more than) @$", r"@ = @ + \1", p)
    return p


def interpret(family, text, claim):
    """Return one verified term from a locally aligned clause or abstain."""
    if "gap" in (claim.field, claim.driver):
        require(re.search(r"\b(?:total|diametral|diametrical)\b", claim.clause.read(text), re.I))
    p = _pattern(family, text, claim)
    frame = features.Frame(
        claim.sentence,
        claim.field,
        (claim.driver,) if claim.driver else (),
        bool(claim.source and claim.source < claim.target),
        p,
    )
    result = frame_math.interpret(features._prepare(family, frame))
    require(len(result) == 1)
    return result[0]


def verify(family, text, groups):
    """Verify every corroborating span independently. Never vote on operators."""
    spans = segment(text)
    result = {}
    for key, group in groups.items():
        terms = defaultdict(dict)
        for model, claim in group.items():
            try:
                require(not guarded(family, spans[claim.sentence - 1].quote))
                term = interpret(family, text, claim)
            except ValueError:
                continue
            terms[term][model] = claim
        if len(terms) == 1:
            term, votes = next(iter(terms.items()))
            if len(votes) >= 2:
                result[key] = (term, votes)
    return result
