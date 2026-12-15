"""Non-neural text controls for the same bounded construction grammar.

The parser knows the training terminology and engineering synonyms. Retrieval
uses only a training index. All retrieval arms share the same
nearest example and one role alignment, including requests for clarification.
"""

from array import array
from collections import Counter
import re

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix

from formacad.data.design_requests import Example
from formacad.data.design_schema import required
from formacad.models.design_text import ANGLE, LENGTH_UNITS, SPECIAL, Proposal, Request, assemble

# The table encodes recognizable labels, not templates or parameter ranges.
_PLATE = {
    "length": "length|long|x length",
    "width": "width|wide|y width",
    "thickness": "thickness|thick|gauge",
    "inset": "inset|edge inset|offset|hole offset|from each edge|from edges|from edge",
    "bore": "bore|hole diameter|corner bore|diameter corner holes|diameter holes|drill size",
    "diameter": "pocket diameter|diameter pocket|recess diameter|diameter recess|pocket dia",
    "depth": "depth|deep|pocket depth|recess depth",
}
_RING = {
    "diameter": "od|outer diameter|outside diameter|ring od|ring outer diameter|external diameter",
    "bore": "id|bore|ring id|ring bore|inside diameter|inner diameter|internal diameter",
    "height": "height|high|tall|axial length",
    "wall": "wall|walls|seat wall|sleeve wall|wall thickness",
    "clearance": "diametral clearance|diametral play|diameter gap|diametral gap|diameter clearance",
    "tolerance": "symmetric tolerance|tolerance|tolerances|plus or minus",
}
_PLANTER = {
    "diameter": "od|diameter|outer diameter|outside diameter|pot diameter",
    "height": "height|high|tall",
    "wall": "wall|walls|wall thickness|sidewall|thick walls",
    "floor": "floor|bottom|base thickness|floor thickness|thick bottom|base",
    "ribs": "ribs|raised ribs|rib count|spiral ribs|flutes|helical ribs",
    "twist": "twist|total twist|turn through|rotation|rotate|twist angle",
    "drains": "drains|drain holes|drain count|drainage holes|drainage ports",
    "bore": "bore|drain bore|drain diameter|diameter drain holes|hole diameter|drain hole diameter",
    "clearance": "radial clearance|radial gap|gap per side|clearance per side|radial play",
}
_SHAFT = {
    "diameter": "shaft diameter|shaft od|shaft outside diameter|shaft dia|diameter shaft",
    "length": "shaft length|shaft overall length|shaft axial length|shaft oal|long shaft",
    "wall": "bushing wall|bushing wall thickness|bush wall|bushing radial thickness",
    "height": "barrel length|bushing length|bushing barrel length|bush length|insertion depth",
    "flange": "flange thickness|flange axial length|thick flange|thick flanges",
    "clearance": _RING["clearance"],
    "tolerance": _RING["tolerance"] + "|tol",
    "span": "housing length|housing span|housing axial length|long housing",
    "shell": "housing wall|housing radial wall|housing wall thickness|housing shell",
}
_UNSUPPORTED = set(
    "logo roundover roundoff bevel beveled chamfer fillet threaded threads stud hexagonal "
    "hexagon hinged lid slot slotted handle emboss countersink countersunk gear taper tapered "
    "without omit except remove no not".split()
)
_BOUNDARY = {",", ";", ".", "!", "?", SPECIAL[2]}


def _grammar(words):
    """Infer even requested features with *missing* dimensions from operation cues."""
    plate = bool(words & {"plate", "slab", "panel"})
    pot = bool(words & {"planter", "flowerpot", "pot"})
    ring = bool(words & {"ring", "collar"}) and bool(words & {"seat", "sleeve", "socket"})
    if sum((plate, pot, ring)) != 1:
        return None, None
    if plate:
        ops = ["plate"]
        if words & {"corner", "corners", "hole", "holes", "bore", "drill", "inset"}:
            ops.append("drill")
        if words & {"pocket", "recess", "depth", "deep"}:
            ops.append("pocket")
        return tuple(ops), _PLATE
    if ring:
        return ("ring", "seat"), _RING
    ops = ["planter"]
    if words & {"spiral", "ribs", "rib", "flutes", "twist", "helical"}:
        ops.append("spiral")
    if words & {"drain", "drains", "drainage", "bore"}:
        ops.append("drain")
    if words & {"tray", "saucer"}:
        ops.append("saucer")
    return tuple(ops), _PLANTER


def _neighbours(tokens, position):
    """Return up to four adjacent words on each side, nearest first."""

    def side(direction):
        words = []
        for i in range(position + direction, position + direction * 7, direction):
            if not 0 <= i < len(tokens) or tokens[i] in _BOUNDARY:
                break
            if tokens[i] in LENGTH_UNITS or tokens[i] in ANGLE:
                continue
            if tokens[i] in {":", "=", "to", "of", "at", "is", "the", "+", "/", "-", "±"}:
                continue
            words.append(tokens[i])
            if len(words) == 4:
                break
        return words

    return side(-1), side(1)


def _label_score(context, labels):
    left, right = context
    best = 0
    for label in labels.split("|"):
        phrase = label.split()
        size = len(phrase)
        if left[:size] == phrase[::-1] or right[:size] == phrase:
            best = max(best, size)
    return best


def parse(request: Request, *, extended=False) -> Proposal:
    """Match labelled quantities jointly, refusing unsupported or incomplete requests."""
    tokens = request.tokens
    words = set(tokens)
    if words & _UNSUPPORTED or re.search(r"\bround (?:every|the|all) edge", " ".join(tokens)):
        return Proposal(None, "unsupported")
    ops, labels = _grammar(words)
    if extended and {"shaft", "housing"} <= words:
        ops = ("shaft", "bushings", "housing")
        if "spacer" in words or "distance sleeve" in " ".join(tokens):
            ops += ("spacer",)
        labels = _SHAFT
    elif extended and labels is _PLATE:
        labels = {
            **_PLATE,
            "length": "length|long|x|x span|x dimension|l",
            "width": "width|wide|y|y span|y dimension|w",
            "thickness": "thickness|thick|gauge|z|t",
        }
    if ops is None:
        return Proposal(None, "unclear-family")
    fields = required(ops)
    roles = ["ignore"] * len(request.positions)
    rows, indices = [], []
    for index, position in enumerate(request.positions):
        left, right = context = _neighbours(tokens, position)
        unit = tokens[position + 1] if position + 1 < len(tokens) else ""
        if "drill" in ops and right[:2] == ["corner", "holes"] and unit == "corner":
            if request.numbers[index] != "4":
                return Proposal(None, "unsupported-hole-count")
            continue
        scores = []
        for field in fields:
            score = _label_score(context, labels[field])
            if unit in ANGLE:
                score = 1 if field == "twist" else 0
            elif unit in LENGTH_UNITS and field in {"drains", "ribs", "twist"}:
                score = 0
            elif field in {"drains", "ribs"}:
                # A count usually precedes its noun unless introduced by "count".
                if left[:1] == ["count"]:
                    score = 3 * _label_score((left, []), labels[field])
                else:
                    score = max(score, 3 * _label_score(([], right), labels[field]))
            scores.append(score)
        rows.append(scores)
        indices.append(index)
    if len(rows) != len(fields):
        return Proposal(None, "quantity-count")
    scores = np.asarray(rows)
    # Insist on a positive label match for every value before breaking ties by specificity.
    pairs = linear_sum_assignment(scores + 100 * (scores > 0), maximize=True)
    for row, col in zip(*pairs, strict=True):
        if not scores[row, col]:
            return Proposal(None, "unclear-label")
        roles[indices[row]] = fields[col]
    return assemble(request, ops, roles)


def _terms(request):
    words = [
        "mm" if word in LENGTH_UNITS else "deg" if word in ANGLE else word
        for word in request.tokens
        if word.isalpha() or word == SPECIAL[2] or word in ANGLE
    ]
    return Counter([*words, *zip(words, words[1:])])


def _matrix(requests, vocabulary, *, grow):
    indices, values, offsets = array("i"), array("f"), array("i", [0])
    for request in requests:
        for term, count in _terms(request).items():
            if grow:
                vocabulary.setdefault(term, len(vocabulary))
            if term in vocabulary:
                indices.append(vocabulary[term])
                values.append(count)
        offsets.append(len(indices))
    return csr_matrix((values, indices, offsets), shape=(len(requests), len(vocabulary)))


def _normalize(matrix, idf):
    matrix.data *= idf[matrix.indices]
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    matrix.data /= np.repeat(np.maximum(norms, 1), np.diff(matrix.indptr))


def _context(request, position):
    """Weight nearby words most, retaining side information and quantity kind."""
    tokens = request.tokens
    unit = tokens[position + 1] if position + 1 < len(tokens) else ""
    kind = "length" if unit in LENGTH_UNITS else "angle" if unit in ANGLE else "unitless"
    vector = Counter({("unit", kind): 6})
    for side, words in enumerate(_neighbours(tokens, position)):
        for distance, word in enumerate(words):
            weight = 4 - distance
            vector[word] += weight
            vector[(side, word)] += weight
    return vector


def _conventions(query, ops, roles):
    """Two deterministic controls on identical aligned numbers and operations.

    Only the *query* supplies direction and fit cues. No source convention or
    target label is available. Use the same engineering definitions as review
    but do not run the neural verifier or any geometry checks here.
    """
    from formacad.inspect import design_binding_review as review

    phrase = re.sub(r"\b(anti|counter) (?:- )?clockwise\b", "counterclockwise", " ".join(query.tokens))
    signs = {review._CLOCK[word] for word in phrase.split() if word in review._CLOCK}
    direction = None
    if "twist" in roles:
        index = roles.index("twist")
        pos = query.positions[index]
        if (
            len(signs) > 1
            or (not signs and not query.numbers[index].startswith(("+", "-")))
            or (pos and query.tokens[pos - 1] in {"+", "-", "±"})
            or review._REVERSE.search(phrase)
        ):
            return (Proposal(None, "check-twist"),) * 2
        if signs:
            direction = "clockwise" if -1 in signs else "counterclockwise"
    elif signs:
        return (Proposal(None, "check-twist"),) * 2
    directed = assemble(query, ops, roles, direction=direction)
    if "clearance" not in roles or not directed.program:
        return directed, directed
    pos = query.positions[roles.index("clearance")]
    basis = None
    for start, end in review._clauses(query.tokens):
        clause = query.tokens[start:end]
        radial, diametral = review._basis(clause)
        if radial or diametral:
            if (
                radial == diametral
                or basis
                or not start <= pos < end
                or clause.count(SPECIAL[2]) != 1
            ):
                return directed, Proposal(None, "check-fit")
            basis = "radial" if radial else "diametral"
    if not basis:
        return directed, Proposal(None, "check-fit")
    return directed, assemble(query, ops, roles, direction=direction, basis=basis)


def _transfers(source: Request, example: Example, query: Request, conventions):
    if example.target is None or len(query.positions) != len(example.roles):
        reason = "nearest-clarify" if example.target is None else "quantity-count"
        return (Proposal(None, reason),) * (3 if conventions else 1)
    reference = [_context(source, i) for i in source.positions]
    current = [_context(query, i) for i in query.positions]
    scores = [[sum((a & b).values()) for b in reference] for a in current]
    _, cols = linear_sum_assignment(scores, maximize=True)
    roles = [example.roles[j] for j in cols]
    ops = example.target.ops
    aligned = assemble(query, ops, roles)
    if conventions:
        return aligned, *_conventions(query, ops, roles)
    return (aligned,)


def retrieve(
    train: list[Example], train_requests: list[Request], queries: list[Request], *, conventions=False
) -> list[tuple[Proposal, ...]]:
    """Cosine nearest neighbour on word and bigram TF-IDF, ties by training order.

    Return the copied and aligned drafts. With conventions also return the
    aligned draft with direction rules, then with both direction and fit rules.
    """
    if not train or len(train) != len(train_requests):
        raise ValueError("a paired training corpus is required")
    if any(len(r.positions) != len(e.roles) for e, r in zip(train, train_requests, strict=True)):
        raise ValueError("training role misalignment")
    vocabulary = {}
    corpus = _matrix(train_requests, vocabulary, grow=True)
    df = np.bincount(corpus.indices, minlength=len(vocabulary))
    idf = 1 + np.log((1 + len(train)) / (1 + df))
    _normalize(corpus, idf)
    result = []
    # Bound the dense score array to around 29 MiB for a 60,000-request corpus.
    for start in range(0, len(queries), 128):
        chunk = queries[start : start + 128]
        batch = _matrix(chunk, vocabulary, grow=False)
        _normalize(batch, idf)
        nearest = (corpus @ batch.T.toarray(order="C")).argmax(axis=0)
        for i, query in zip(nearest, chunk, strict=True):
            example = train[i]
            copied = Proposal(example.target, "draft" if example.target else "nearest-clarify")
            result.append((copied, *_transfers(train_requests[i], example, query, conventions)))
    return result
