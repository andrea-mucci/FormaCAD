"""Align ordered, distinct ownership labels and measured quantities within sentences."""

import re
from collections import defaultdict

from .evidence_check import marks
from .spec import TERM
from .witness import has


def verify(plan, evidence, hints, issue):
    by_sentence = defaultdict(list)
    for k, b, i in plan.facts:
        if not TERM.fullmatch(b) and "offset" in evidence[k]:
            by_sentence[i].append((k, evidence[k]["offset"]))
    for i, assignments in by_sentence.items():
        p = plan.spans[i - 1]
        if len(assignments) < 2:
            continue
        s = p.quote.lower()
        starts = [m.pos for m in marks(s)]
        positions = {}
        for k, pos in assignments:
            if pos not in starts:
                raise issue("unlocated value", i, p.quote)
            cue = has(hints[k], s)
            if cue:
                positions[k] = cue.start()
        # Even with perfect agreement, distinguish "X and Y, 10 and 5"
        # from "Y is 10, X is 5". Never transfer the former's labels to the latter.
        ordered = sorted((positions[k], pos) for k, pos in assignments if k in positions)
        if len(set(j for j, _ in ordered)) != len(ordered) or any(
            b[1] <= a[1] for a, b in zip(ordered, ordered[1:])
        ):
            raise issue("crossed feature labels", i, p.quote)
        for k, pos in assignments:
            if k not in positions:
                continue
            # Explicitly labelled runs separated by conjunctions must own their own values.
            for chunk in re.finditer(r".+?(?=,|\band\b|$)(?:,|\band\b|$)", s):
                if not chunk.start() <= pos < chunk.end():
                    continue
                local = {a for a, _ in assignments if has(hints[a], chunk[0])}
                if (
                    local
                    and k not in local
                    and len(marks(chunk[0])) == 1
                    and not has("respectively|in order", s)
                ):
                    raise issue("wrong feature clause", i, p.quote)
