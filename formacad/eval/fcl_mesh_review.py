"""Aggregate-only comparison on private JSONL. Label the neutral clause with
'relation' in addition to the FCL/0.34 keys. Only text reaches the reader.
Replay both driver orders and all gap bases, including unsuccessful paths.
"""

import json
import sys
from collections import Counter
from fractions import Fraction

from formacad.eval import fcl_relation_review as previous
from formacad.eval.fcl_conversation import _answer, _checked, _revision
from formacad.fcl import mesh_review, relation_review
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.evidence_check import decimal
from formacad.fcl.ground import segment
from formacad.fcl.spec import Design, require
from formacad.fcl.transmission import ROLES

READERS = {"0.34": relation_review, "0.35": mesh_review}


def _proof(row, member, name, count, citation):
    span = segment(row["text"])[citation - 1]
    require(member["component"] == name and member["count"] == count)
    require(member["sentence"] == citation)
    for word, offset in ((name, "name_start"), (count, "count_start")):
        i = member[offset]
        require(type(i) is int and span.start <= i and i + len(word) <= span.end)
        require(row["text"].startswith(word, i))


def _confirm(q, row, names, values, refs):
    index = row["relation"]
    clause = segment(row["text"])[index - 1]
    require(q["field"] == "mesh" and q["sentence"] == index)
    require(q["clause"] == vars(clause))
    require(q["support"] == sorted({index, refs["driver"], refs["driven"]}))
    members = {m["component"]: m for m in q["participants"]}
    require(len(members) == len(q["participants"]) == 2)
    for role, name in names.items():
        _proof(row, members[name], name, values[role], refs[role])
    return dict(sentence=index, participants=sorted(names.values()), meaning="mesh_only")


def _path(reader, row, branch):
    name, design, refs, key, answer = branch
    values = dict(design.items)
    hidden = design.impact([key]) if key else set()
    (other,) = set(row["names"]) - {name}
    names = dict(driver=name, driven=other)
    stats = Counter(
        paths=1,
        exact=0,
        failures=0,
        changed=0,
        questions=0,
        wrong_fields=0,
        premature=0,
        confirmations=0,
        successful_questions=0,
    )
    revisions = set()
    try:
        session = reader.Session(two_gears=True)
        view = session.start(row["text"])
        missing = hidden | set(ROLES)
        correct = previous._match(view, design, refs, missing, stats)
        if "component_proof" in view or "mesh_confirmation" in view:
            stats["premature"] += 1
            return stats
        confirm = None
        # A driver and at most one independent measurement follow an
        # optional evidence turn. Count even unanswerable prompts.
        for _ in range(3):
            q = view["question"]
            if not q:
                break
            stats["questions"] += 1
            if q["kind"] == "evidence" and not revisions:
                value = _confirm(q, row, names, values, refs)
                confirm = q
                stats["confirmations"] += 1
            elif "driver" in missing:
                require(q["kind"] == "relationship")
                value = previous._driver(view, row, name, values, refs)
                require(row["relation"] in q["support"])
                missing = hidden
            elif key and key in missing:
                require(q["field"] == key)
                value = answer
                if answer in ("total", "per_side"):
                    total = dict(Design.parse(row["line"]).items)["gap"]
                    require(q["kind"] == "convention" and q["sentence"] == refs[key])
                    require(
                        q["options"]
                        == [
                            dict(convention="total", gap=total),
                            dict(convention="per_side", gap=decimal(2 * Fraction(total))),
                        ]
                    )
                else:
                    require(q["kind"] == "measurement" and q["unit"] == "mm" and q["sentence"] == 0)
                missing = set()
            else:
                raise ValueError("unnecessary question")
            revisions.add(view["revision"])
            before = {r["field"]: r for r in view["fields"] if "suggestion" in r}
            view = session.reply(_answer(view, q["field"], value))
            _revision(view, revisions)
            after = {r["field"]: r for r in view["fields"]}
            stats["changed"] += sum(after.get(k) != v for k, v in before.items())
            correct &= previous._match(view, design, refs, missing, stats)
            if confirm:
                record = view["mesh_confirmation"]
                require(
                    record["turn"] == 2
                    and record["source"] == "reply"
                    and record["meaning"] == "mesh_only"
                )
                require(all(record[k] == confirm[k] for k in ("participants", "clause")))
            if "driver" in missing:
                require("component_proof" not in view)
            else:
                proof = view["component_proof"]
                require(proof["sources"] == ["reply"] and proof["turn"] == 2 + bool(confirm))
                require(proof["clarified_sentence"] == row["relation"] and proof["flow"] == [])
                if confirm:
                    require(proof["mesh_turn"] == 2)
                if key and key not in missing:
                    require(after[key]["turn"] == 3 + bool(confirm))
                for role in ROLES:
                    require(after[role]["turn"] == proof["turn"])
                    _proof(row, proof[role], names[role], values[role], refs[role])
        stats["exact"] = int(
            correct
            and not missing
            and not stats["changed"]
            and not any(
                view[k]
                for k in ("open_fields", "unresolved_sentences", "waiting", "question", "warnings")
            )
        )
        if stats["exact"]:
            stats["successful_questions"] = stats["questions"]
            stats["with_confirmation"] = int(bool(confirm))
    except FAIL + (RuntimeError,):
        stats["failures"] = 1
    return stats


def _control(reader, text):
    try:
        view = reader.Session(two_gears=True).start(text)
        _, fields = _checked(view)
        released = bool(set(ROLES) & fields.keys() or view.get("component_proof"))
        asked = (view["question"] or {}).get("field") in ("mesh", "driver")
        return Counter(
            controls=1,
            held=int(not (released or asked)),
            leaked=int(released),
            unsafe_question=int(asked),
        )
    except FAIL + (RuntimeError,):
        return Counter(controls=1, control_failures=1)


def score(lines):
    totals = {arm: Counter() for arm in READERS}
    seen = set()
    for line in lines:
        require(type(line) is str and 0 < len(line) <= 65536)
        row = json.loads(line, object_pairs_hook=unique)
        require(type(row) is dict and type(row["text"]) is str and row["text"] not in seen)
        seen.add(row["text"])
        spans = segment(row["text"])
        if set(row) == {"text", "group"}:
            require(type(row["group"]) is str and row["group"])
            for arm, reader in READERS.items():
                totals[arm].update(_control(reader, row["text"]))
            continue
        i = row["relation"]
        paths = list(previous._branches({k: v for k, v in row.items() if k != "relation"}))
        require(type(i) is int and 1 <= i <= len(spans) and i not in row["refs"].values())
        group = (
            "fit" if row.get("ambiguous") else "missing" if 0 in row["refs"].values() else "driver"
        )
        completed = {}
        for arm, reader in READERS.items():
            results = [_path(reader, row, branch) for branch in paths]
            complete = all(o["exact"] for o in results)
            completed[arm] = complete
            counts = totals[arm]
            counts["requests"] += 1
            counts["complete"] += int(complete)
            counts[group + "_requests"] += 1
            counts[group + "_complete"] += int(complete)
            for outcome in results:
                counts.update(outcome)
        totals["0.35"]["gains"] += int(completed["0.35"] and not completed["0.34"])
        totals["0.35"]["losses"] += int(completed["0.34"] and not completed["0.35"])
    require(seen)
    return totals


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid mesh benchmark. No partial score published.")
