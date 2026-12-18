"""Aggregate comparison of feature identification, arithmetic and reviewed graphs."""

import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction

from formacad.eval import fcl_reference
from formacad.eval.fcl_dimensions import _predictions
from formacad.eval.fcl_followup import _observe
from formacad.eval.fcl_parametric import compare
from formacad.fcl import feature_review, features, frame_math, reference_review
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.evidence_check import decimal
from formacad.fcl.ground import segment
from formacad.fcl.parametric import dimension_change
from formacad.fcl.projection import family_of
from formacad.fcl.spec import TERM, Design, require

READERS = {"0.26": reference_review.Session, "0.27": feature_review.Session}


def _source(term):
    m = TERM.fullmatch(term)
    return m[1] if m else None


def stages(row):
    """Count each cited assignment once. A competing candidate is a miss.

    This measures hypothesized assignments, not every noun in the sentence.
    No expected family or target is supplied to the reader.
    """
    result = Counter()
    try:
        index = features.identify(family_of(row["text"]), row["text"])
    except FAIL:
        index = None
    frames = defaultdict(list)
    if index:
        for s in index.sentences:
            for frame in s.frames:
                frames[(index.family, frame.sentence, frame.target)].append(frame)
    design = Design.parse(row["line"])
    for k, value in design.items:
        terms = {value}
        if "alternative" in row:
            if k != row["target"]:
                continue
            terms.add(row["alternative"])
        kind = "pair" if len(terms) == 2 else "link" if _source(value) else "literal"
        result[kind + "s"] += 1
        found = frames.pop((design.family, row["refs"][k], k), [])
        if len(found) != 1:
            result[kind + ("_competing" if found else "_missing")] += 1
            continue
        result[kind + "_target"] += 1
        frame = found[0]
        if set(frame.sources) != {_source(t) for t in terms} - {None}:
            result[kind + "_wrong_sources"] += 1
            continue
        result[kind + "_roles"] += 1
        observed = frame_math.interpret(frame)
        if set(observed) == terms:
            result[kind + "_math"] += 1
        elif observed:
            result[kind + "_wrong_math"] += 1
    if "alternative" not in row:
        result["extra_frames"] = sum(map(len, frames.values()))
    return result


def _triple(rows):
    require(type(rows) is list and len(rows) == 3 and all(type(r) is dict for r in rows))
    a, b, c = rows
    designs = fcl_reference._pair(c)
    k = c["target"]
    src = []
    for row, d in zip((a, b), designs, strict=True):
        require(
            row.keys() == {"text", "line", "refs"}
            and row["line"] == d.line
            and row["refs"] == c["refs"]
        )
        source = _source(dict(d.items)[k])
        require(source and not _source(dict(d.items)[source]))
        src.append(source)
    parts = [segment(r["text"]) for r in rows]
    require(len({len(x) for x in parts}) == 1)
    for i, spans in enumerate(zip(*parts, strict=True), start=1):
        if i != c["refs"][k]:
            require(len({p.quote for p in spans}) == 1)
    equal = designs[0].resolve()[src[0]] == designs[0].resolve()[src[1]]
    return k, src, equal


def _diverges(predictions, target, sources):
    """Apply the same single edit to both predicted designs in both directions."""
    for root in sources:
        for delta in (Fraction(1, 100), Fraction(-1, 100)):
            try:
                changes = []
                for design in predictions:
                    before = design.resolve()
                    number = decimal(before[root] + delta)
                    after, _ = dimension_change(design, design.rev, root, number)
                    diff = after.resolve()[target] - before[target]
                    changes.append(diff)
                if [bool(x) for x in changes] == [s == root for s in sources]:
                    break
            except FAIL:
                pass
        else:
            return False
    return True


def _evaluate(row, group, totals):
    text = row["text"]
    segment(text)
    pair = fcl_reference._pair(row) if "alternative" in row else None
    if "line" in row:
        totals[group]["stages"].update(stages(row))
    successes = {}
    for name, reader in READERS.items():
        session = reader()
        result = _observe(session, text)
        if pair:
            stats = fcl_reference._ambiguous(reader, session, result, row, pair)
            successes[name] = bool(
                stats["both_exact"]
                and not stats["suggested"]
                and not stats["dependent_suggestions"]
            )
        else:
            family, fields = _predictions(result) if result else (None, {})
            stats = compare(row, family, fields)
            stats["failed"] += int(result is None)
            stats["questions"] += int(bool(result and result["question"]))
            if group == "controls":
                successes[name] = bool(
                    result and not stats["questions"] and not stats["target_suggested"]
                )
            elif stats["complete"]:
                d = Design.parse(row["line"])
                successes[name] = Design(family, tuple((k, fields[k][0]) for k, _ in d.items))
            else:
                successes[name] = None
        totals[group][name].update(stats)
    left, right = map(bool, successes.values())
    totals[group]["paired"][
        ("kept" if right else "lost") if left else ("gained" if right else "neither")
    ] += 1
    return successes


def score(lines):
    totals = defaultdict(lambda: defaultdict(Counter))
    seen = set()
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 32768)
        obj = json.loads(raw, object_pairs_hook=unique)
        require(type(obj) is dict)
        if "triple" in obj:
            require(obj.keys() == {"triple"})
            rows = obj["triple"]
            k, sources, equal = _triple(rows)
        else:
            rows = [obj]
        responses = []
        for row in rows:
            text = row["text"]
            require(text not in seen)
            seen.add(text)
            group = (
                "ambiguous"
                if "alternative" in row
                else "controls"
                if "line" not in row
                else "explicit"
                if len(rows) > 1
                else "ordinary"
            )
            responses.append(_evaluate(row, group, totals))
        if len(rows) > 1:
            a, b, c = responses
            for name in READERS:
                both = bool(a[name] and b[name])
                stats = totals["triples"][name]
                stats.update(cases=1, both_exact=int(both), all_exact=int(both and c[name]))
                if equal:
                    stats["equal"] += 1
                    stats["equal_both"] += int(both)
                    stats["equal_all"] += int(both and c[name])
                    stats["equal_diverged"] += int(
                        both and _diverges([a[name], b[name]], k, sources)
                    )
    require(seen)
    return totals


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid evaluation input. No partial score published.")
