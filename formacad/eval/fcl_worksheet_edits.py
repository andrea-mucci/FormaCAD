"""Diagnostic ceiling with a simulated author supplying exact replacements.

Run separately from unassisted reading. Author text is built from the answer
key, never by inference. This probe cannot establish language accuracy.
"""

import json
import sys
from collections import Counter

from formacad.eval import (
    fcl_clause_map,
    fcl_relation_review,
    fcl_scope_review,
    fcl_worksheet_review,
)
from formacad.fcl import worksheet_review
from formacad.fcl.console import unique
from formacad.fcl.ground import segment
from formacad.fcl.spec import TERM, Design, require

_LABELS = {
    "module": "Module",
    "shaft": "Shaft diameter",
    "face": "Face width",
    "key": "Key width",
    "gap": "Total clearance",
    "backlash": "Backlash",
}


def _author(row, target, i):
    if i == target.scope:
        return "scope", "Transmission"
    if i == target.mesh:
        a, b = target.members
        return "mesh", f"{a.name} meshes with {b.name}"
    for member in target.members:
        if i == member.sentence:
            return "declaration", f"Gear {member.name} has {member.count} teeth"
    (field,) = [k for k, ref in row["refs"].items() if ref == i]
    term = dict(Design.parse(row["line"]).items)[field]
    if field == "gap":
        require(row.get("fit_surface") == "shaft_to_bore" and not TERM.fullmatch(term))
        basis = "" if row.get("ambiguous") else "total "
        return field, f"Both bores need {basis}clearance {term} mm"
    label = _LABELS[field]
    if m := TERM.fullmatch(term):
        base = _LABELS[m[1]].lower()
        body = {
            None: base,
            "*": "twice the " + base,
            "/": "half the " + base,
            "+": f"{base} plus {m[3]} mm",
            "-": f"{base} minus {m[3]} mm",
        }[m[2]]
        return field, f"{label} equals {body}"
    return field, f"{label} {term} mm"


def probe(row):
    """Offer up to four corrections in source order. Never correct controls."""
    if set(row) == {"text", "group"}:
        require(type(row["group"]) is str and row["group"])
        segment(row["text"])
        return Counter(controls_excluded=1)
    target = fcl_clause_map._reference(row)
    list(
        fcl_relation_review._branches(
            {k: v for k, v in row.items() if k not in ("fit_surface", "relation")}
        )
    )
    counts = Counter(requests=1)
    session = worksheet_review.Session(two_gears=True)
    text = row["text"]
    touched = set()
    try:
        view = session.start(text)
        if view["question"]:
            counts["already_actionable"] += 1
            return counts
        counts["stalled"] += 1
        while not view["question"] and len(touched) < 4:
            fcl_scope_review._closed(session)
            todo = [
                r["clause"]
                for r in view.get("worksheet", [])
                if r["issue"] == "unread" and r["clause"]["index"] not in touched
            ]
            if not todo:
                break
            first = todo[0]
            i = first["index"]
            require(first == vars(segment(text)[i - 1]))
            kind, replacement = _author(row, target, i)
            require(replacement != first["quote"])
            counts["attempts"] += 1
            view = session.revise_clause(
                revision=view["revision"],
                sentence=i,
                quote=first["quote"],
                replacement=replacement,
            )
            text = text[: first["start"]] + replacement + text[first["end"] :]
            require(view["sentences"] == [vars(s) for s in segment(text)])
            counts["edits"] += 1
            counts["supplied_" + kind] += 1
            touched.add(i)
        fcl_scope_review._closed(session)
        if view["question"]:
            counts["resumed"] += 1
            for q in [
                view["question"],
                *view.get("independent", ()),
                *view.get("restatement_questions", ()),
            ]:
                q.pop("token", None)
            require(view == worksheet_review.review(text, two_gears=True))
            # Compare both readers from scratch on exactly the revised text.
            totals, _ = fcl_worksheet_review.evaluate(row | dict(text=text))
            for arm, c in totals.items():
                counts["after_" + arm] += c["complete"]
                counts["failures"] += c["failures"]
            if totals["0.40"]["complete"]:
                counts[f"complete_after_{len(touched)}"] += 1
                counts["edits_on_completions"] += len(touched)
    except fcl_scope_review.ERRORS:
        counts["blocked_edits"] += 1
    return counts


def score(lines):
    seen = set()
    counts = Counter()
    for line in lines:
        require(type(line) is str and 0 < len(line) <= 65536)
        row = json.loads(line, object_pairs_hook=unique)
        require(row["text"] not in seen)
        seen.add(row["text"])
        counts.update(probe(row))
    require(seen)
    return counts


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except fcl_scope_review.ERRORS:
        sys.exit("Invalid author benchmark. No partial score published.")
