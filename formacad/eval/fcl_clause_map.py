"""Score fixed map proposals from local JSON lines, emitting aggregates only.

Each record has 'row' (the FCL/0.35 case) and 'outputs' (three raw model
strings). Only text and raw strings enter the worksheet. Simulated replies
are conditional on exact evidence. The supplied rewrite arm is separate.
"""

import json
import sys
from collections import Counter
from types import SimpleNamespace

from formacad.eval import fcl_mesh_review as bench
from formacad.eval import fcl_restatement
from formacad.fcl import clause_map, map_review, mesh_review
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.drive_evidence import Member
from formacad.fcl.ground import segment
from formacad.fcl.locators import MODELS
from formacad.fcl.spec import Design, digest, require
from formacad.fcl.transmission import ROLES

ARMS = ("0.35", "local", *MODELS, "consensus")


def _reference(row):
    spans = segment(row["text"])
    refs, edge = row["refs"], row["relation"]
    require(type(edge) is int and edge not in refs.values())
    (scope,) = {s.index for s in spans} - {edge, *refs.values()}
    terms = dict(Design.parse(row["line"]).items)
    members = [Member(name, terms[k], refs[k]) for name, k in zip(row["names"], ROLES, strict=True)]
    return clause_map.Map(
        scope,
        tuple(sorted(members, key=lambda x: x.sentence)),
        edge,
        tuple(refs[k] for k in clause_map.AXES),
    ).validate(len(spans))


def _proposal(outputs, size, key):
    maps = Counter()
    for raw in outputs.values():
        try:
            maps[clause_map.parse(raw, size)] += 1
        except FAIL:
            continue
    vote = [claim for claim, n in maps.items() if n >= min(2, len(outputs))]
    counts = Counter(map_returned=int(bool(vote)))
    if key is not None and vote:
        (claim,) = vote
        counts.update(
            exact_map=int(claim == key),
            correct_members=int(claim.members == key.members),
            correct_scope=int(claim.scope == key.scope),
            correct_mesh=int(claim.mesh == key.mesh),
            correct_dimensions=int(claim.dimensions == key.dimensions),
        )
    return counts


def _check_prompt(q, text, key, sources):
    spans = segment(text)
    record = q["map"]
    require(key is not None and q["sentence"] == key.mesh)
    require(record["scope"] == vars(spans[key.scope - 1]))
    require(record["declarations"] == [vars(spans[m.sentence - 1]) for m in key.members])
    require(record["dimensions"] == dict(zip(clause_map.AXES, key.dimensions, strict=True)))
    require(q["map_support"] == sorted({key.scope, key.mesh, *(m.sentence for m in key.members)}))
    require(record["sources"] and set(record["sources"]) <= sources)
    require(len(set(record["sources"])) >= min(len(sources), 2))
    data = [text, record, q["clause"], q["participants"]]
    require(q["map_revision"] == digest(json.dumps(data, sort_keys=True)))


def _reader(outputs, local, key, before):
    # The answer key is used by this simulated writer only. Verify the full
    # confirmation, including the renewed receipt on every subsequent turn.
    class Reply:
        def __init__(self, *, two_gears):
            self.session = map_review.Session(
                two_gears=two_gears, local=local, minimum=1 if len(outputs) == 1 else 2
            )
            self.confirm = None

        def start(self, text):
            self.text = text
            view = self.session.start(text, outputs or None)
            old, new = bench._checked(before)[1], bench._checked(view)[1]
            require(all(new.get(k) == claim for k, claim in old.items()))
            q = view["question"] or {}
            if "map" in q:
                self.confirm = q
            return view

        def reply(self, answer):
            if self.confirm and answer["field"] == "mesh":
                _check_prompt(self.confirm, self.text, key, {"local"} if local else set(outputs))
                answer["value"]["confirm_map"] = self.confirm["map_revision"]
            view = self.session.reply(answer)
            if self.confirm:
                for k in ("map", "map_revision"):
                    require(view["mesh_confirmation"][k] == self.confirm[k])
            return view

    return SimpleNamespace(Session=Reply)


def _arm(arm, outputs, row, paths, key, before):
    text = row["text"]
    selected = outputs if arm == "consensus" else {arm: outputs[arm]} if arm in MODELS else {}
    stats = _proposal(selected, len(segment(text)), key) if selected else Counter()
    reader = mesh_review if arm == "0.35" else _reader(selected, arm == "local", key, before)
    if key is None:
        stats["control_maps"] = stats.pop("map_returned", 0)
        stats.update(bench._control(reader, text))
        return stats
    group = "fit" if row.get("ambiguous") else "missing" if 0 in key.dimensions else "driver"
    outcomes = [bench._path(reader, row, branch) for branch in paths]
    for result in outcomes:
        stats.update(result)
    complete = int(all(r["exact"] for r in outcomes))
    stats.update(requests=1, complete=complete)
    stats[group + "_requests"] += 1
    stats[group + "_complete"] += complete
    stats["unanswered"] += int(not stats["questions"])
    return stats


def evaluate(row, outputs):
    require(type(outputs) is dict and outputs.keys() == set(MODELS))
    require(all(type(s) is str and len(s) <= 16384 for s in outputs.values()))
    require(type(row) is dict)
    paths, key = [], None
    if set(row) == {"text", "group"}:
        require(type(row["group"]) is str and row["group"])
    else:
        paths = list(bench.previous._branches({k: v for k, v in row.items() if k != "relation"}))
        key = _reference(row)
    try:
        before = mesh_review.review(row["text"], two_gears=True)
    except FAIL + (RuntimeError,):
        before = None
    arms = {arm: _arm(arm, outputs, row, paths, key, before) for arm in ARMS}
    for arm, stats in arms.items():
        if key and arm != "0.35":
            delta = stats["complete"] - arms["0.35"]["complete"]
            stats.update(gains=int(delta > 0), losses=int(delta < 0))
    if key:
        arms["supplied_rewrites"] = fcl_restatement._attempt(row)
    return arms


def score(lines):
    results = {arm: Counter() for arm in (*ARMS, "supplied_rewrites")}
    seen = set()
    for line in lines:
        require(type(line) is str and 0 < len(line) <= 65536)
        data = json.loads(line, object_pairs_hook=unique)
        require(type(data) is dict and data.keys() == {"row", "outputs"})
        text = data["row"]["text"]
        require(type(text) is str and text not in seen)
        seen.add(text)
        for arm, counts in evaluate(**data).items():
            results[arm].update(counts)
    require(seen)
    return results


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid clause map benchmark. No partial score published.")
