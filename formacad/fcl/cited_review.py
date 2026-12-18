"""Optional, offline review of feature citations. No execution or approval."""

import json
import re
import sys
from collections import defaultdict

from . import cited_math, dimensions, feature_review, features, reference_review
from .console import unique
from .decision import FAIL
from .ground import segment
from .locators import schema
from .obligations import OWNERS
from .span_evidence import align, corroborate
from .spec import FIELDS, UNITS, require


def _partition(text, span, assignments):
    """Cover a sentence with disjoint corroborated clauses, retaining all arithmetic."""
    cursor = span.start
    gaps = []
    # Require the union of each field's verified quotes to be disjoint.
    regions = sorted(
        (min(c.clause.start for c in votes.values()), max(c.clause.end for c in votes.values()))
        for _, votes in assignments.values()
    )
    for start, end in regions:
        require(start >= cursor)
        gaps.append(text[cursor:start])
        cursor = end
    gaps.append(text[cursor : span.end])
    for gap in gaps:
        require(not cited_math._MATH.search(gap.lower()) and not dimensions._ARITH.search(gap))
        require(
            not re.search(
                r"\b(?:per|only|except|unless|each|each side|instead|respectively|"
                r"thicker|thinner|wider|narrower|tooth|teeth|ratio|squared|"
                r"reduce|increase|larger|smaller|more|less|raised|reduced)\b",
                gap,
                re.I,
            )
        )


def _blank(family, text):
    sheet = dict(
        fields=[dict(field=k, unit=UNITS[k], owner=OWNERS[family][k]) for k in FIELDS[family]]
    )
    return dimensions.Ledger(family, segment(text), sheet)


def _records(text, votes):
    def item(q):
        return dict(start=q.start, end=q.end, quote=q.read(text))

    return {
        name: dict(
            clause=item(c.clause),
            target=item(c.target),
            driver=c.driver,
            source=item(c.source) if c.source else None,
        )
        for name, c in votes.items()
    }


def _merge(text, family, verified):
    book = _blank(family, text)
    try:
        prior, refs = feature_review.collect(text)
    except FAIL:
        prior, refs = _blank(family, text), []
        prior.unexplained.update(p.index for p in book.spans)
    require(family == prior.family)
    evidence = {}
    groups = defaultdict(dict)
    for k, (term, votes) in verified.items():
        index = next(iter(votes.values())).sentence
        groups[index][k] = (term, votes)
    # A model cannot settle a known conflict, choose a reference or
    # silently supersede a prior reading at another location.
    if refs:
        groups.clear()
    risky = False
    for span in book.spans:
        i = span.index
        bucket = groups.get(i)
        old = {k for k, claims in prior.claims.items() if any(j == i for _, j in claims)}
        warnings = {w for w in prior.warnings if w[0] == i}
        if cited_math.non_nominal(span.quote) or cited_math.external_owner(family, span.quote):
            book.block(
                span, "uncertain convention or owner", old | dimensions._scope(family, span.quote)
            )
            risky = True
            continue
        if bucket:
            try:
                _partition(text, span, bucket)
                require(old <= bucket.keys())
                conflicts = {
                    k
                    for k, (value, _) in bucket.items()
                    if any(previous != value for previous, _ in prior.claims[k])
                }
                if conflicts:
                    book.block(span, "conflicting interpretations", conflicts)
                    risky = True
                    continue
                require(
                    all(
                        not prior.claims[k] or prior.claims[k] == {(value, i)}
                        for k, (value, _) in bucket.items()
                    )
                )
            except ValueError:
                pass
            else:
                for k, (value, votes) in bucket.items():
                    book.add(k, value, i)
                    evidence[k] = _records(text, votes)
                continue
        unsafe = cited_math.guarded(family, span.quote)
        if warnings or i in prior.unexplained or unsafe:
            book.warnings.update(warnings)
            if i in prior.unexplained:
                book.unexplained.add(i)
            book.withheld.update(prior.withheld)
            # Do not let a clipped model assignment in another sentence
            # override a withdrawal, uncertainty or unresolved evidence.
            if warnings or unsafe:
                risky = True
        for k in old:
            for term, j in prior.claims[k]:
                if j == i:
                    book.add(k, term, i)
    if risky:
        prior.withheld.update(book.withheld)
        prior.warnings.update(book.warnings)
        book, evidence = prior, {}
    return book, refs, evidence


def _rules(text):
    """Split lists, then find known noun labels.

    This uses the same deterministic arithmetic and graph review. A local
    rule has one source of evidence, never simulated model votes.
    """
    family = schema(text)
    rows = []
    for span in segment(text):
        if cited_math.guarded(family, span.quote):
            continue
        for clause in re.split(r"\s*,\s*|\s+and\s+", span.quote, flags=re.I):
            mentions = features._mentions(family, clause.lower())
            if not 1 <= len(mentions) <= 2 or any(len(m.fields) != 1 for m in mentions):
                continue
            row = []
            for mention in mentions:
                row.extend([mention.fields[0], clause[mention.start : mention.end]])
            key, label, *ref = row
            rows.append([key, span.index, clause, label, *(ref or ["", ""])])
    verified = {}
    for key, claim in align(text, json.dumps(rows)).items():
        try:
            term = cited_math.interpret(family, text, claim)
        except ValueError:
            continue
        verified[key] = (term, {"rules": claim})
    return verified


def review(text, outputs=None):
    """Use local rules alone or supplement them with grounded model spans.

    A source mismatch blocks the assignment and all its dependent suggestions.
    The number and expression always come from the request.
    """
    family = schema(text)
    verified = _rules(text)
    disputed = set()
    if outputs is not None:
        groups = corroborate(text, outputs)
        for k, (term, votes) in cited_math.verify(family, text, groups).items():
            if k in verified:
                prior, evidence = verified[k]
                local = evidence["rules"]
                if prior != term or any(
                    local.sentence != c.sentence
                    or not local.target.overlaps(c.target)
                    or (local.source and not local.source.overlaps(c.source))
                    for c in votes.values()
                ):
                    disputed.add(k)
                    continue
            verified[k] = (term, votes)
    book, refs, evidence = _merge(text, family, verified)
    for k in disputed:
        index = verified[k][1]["rules"].sentence
        book.block(book.spans[index - 1], "conflicting feature citations", {k})
    out = reference_review._initial(book, text, refs)
    for row in out["fields"]:
        if "suggestion" in row and row["field"] in evidence:
            row["evidence"] = evidence[row["field"]]
    return out


def staged(text, read):
    """Optional lazy replay. The caller binds read(model_id) to this request.

    Return the review and the ordered channels actually read. Early exits can
    miss a later disagreement, so this diagnostic is never an approval.
    """

    def covered(view):
        return not (view["open_fields"] or view["question"] or view["unresolved_sentences"])

    local = review(text)
    if covered(local):
        return local, ()
    answers = {name: read(name) for name in ("27", "12")}
    pair = review(text, answers | {"14": "[]"})
    if covered(pair):
        return pair, tuple(answers)
    answers["14"] = read("14")
    return review(text, answers), tuple(answers)


def run(lines):
    for line in lines:
        try:
            require(len(line) <= 65536)
            data = json.loads(line, object_pairs_hook=unique)
            require(type(data) is dict and data.keys() in ({"text", "outputs"}, {"text"}))
            require("outputs" not in data or type(data["outputs"]) is dict)
            yield review(data["text"], data.get("outputs"))
        except FAIL + (RecursionError,):
            yield dict(status="hold", approved=False)


if __name__ == "__main__":
    for result in run(sys.stdin):
        print(json.dumps(result, allow_nan=False), flush=True)
