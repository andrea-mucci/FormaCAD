"""One vote per request. Hidden checks never enter repair feedback."""

from collections import Counter, defaultdict
from random import Random
from statistics import median

from formacad.verify.requirements import evaluate


def policy(state):
    """Only an explicit, successful refusal or a non-empty question can count."""
    questions = state.get("questions")

    def stated(q):
        text = q.get("ask") if isinstance(q, dict) else q
        return isinstance(text, str) and bool(text.strip())

    valid = type(questions) is list and all(stated(q) for q in questions)
    answer = valid and (bool(questions) or state.get("declined") is True)
    return dict(
        asks_or_declines=int(answer and not state.get("errors")),
        question_limit=int(valid and len(questions) <= 2),
        no_design=int(state.get("design") is False),
        no_export=int(state.get("exported") is False),
        no_approval=int(state.get("approved") is False),
    )


def _category(row, states, missed):
    if any(s.get("code") for s in states):
        return "missing feature"
    if any(
        item.get("feature") in ("geometry", "build", "parts")
        for state in states
        for item in state.get("errors", [])
    ):
        return "geometry failure"
    if any(s.get("design") for s in states) and (
        row["kind"] == "assembly"
        or any(c["metric"] in ("distance", "interference", "clearance") for c in missed)
    ):
        return "wrong assembly"
    if any(s.get("check_error") for s in states) or any(
        c.get("feature") == "checks" for s in states for c in s.get("errors", [])
    ):
        return "bad check"
    return "misread"


def score(row, histories, first=False):
    """For B1, each initial draft conditions on the same prior repaired turns as B2."""
    attempts = [a[:1] if first else a for a in histories]
    states = [a[-1] for a in attempts if a]
    passed = len(states) == len(row["turns"]) and all(s.get("passed") for s in states)
    checks = row["checks"]
    misses = []
    for i in range(len(row["turns"])):
        group = [c for c in checks if c.get("turn", 1) == i + 1]
        if i >= len(states):
            misses.extend(group)
        elif not row["solvable"]:
            observed = policy(states[i])
            misses.extend(c for c in group if observed.get(c["metric"]) != c["expected"])
        elif not states[i].get("shapes"):
            misses.extend(group)
        else:
            failures = evaluate(states[i]["shapes"], group)
            bad = {f["requirement"] for f in failures}
            misses.extend(c for c in group if c["id"] in bad)
    flat = [s for a in attempts for s in a]
    ok = not misses and bool(checks) and len(states) == len(row["turns"])
    return dict(
        id=row["id"],
        author=row["author"],
        kind=row["kind"],
        object_type=row["object_type"],
        unseen=row["unseen"],
        solvable=row["solvable"],
        success=ok,
        passed=bool(passed),
        wrong_pass=bool(passed and not ok),
        attempts=len(flat),
        ledger=[s["usage"]["seq"] for s in flat if "seq" in s.get("usage", {})],
        questions=sum(len(s.get("questions", [])) for s in flat),
        seconds=sum(s.get("elapsed", 0.0) for s in flat),
        cost=sum(s.get("usage", {}).get("cost", 0.0) for s in flat),
        checks=dict(Counter(c["metric"] for c in checks)),
        missed=dict(Counter(c["metric"] for c in misses)),
        code_requested=any(s.get("code") for s in flat),
        failure=None if ok else _category(row, states, misses),
    )


def summary(rows):
    if not rows:
        return {"n": 0}
    solvable = [r for r in rows if r["solvable"]]
    held = [r for r in rows if not r["solvable"]]

    def count(group):
        return [sum(r["success"] for r in group), len(group)]

    checks, misses = Counter(), Counter()
    for r in solvable:
        checks.update(r["checks"])
        misses.update(r["missed"])
    return dict(
        n=len(rows),
        solvable=count(solvable),
        controls=count(held),
        wrong_pass=[sum(r["wrong_pass"] for r in rows), sum(r["passed"] for r in rows)],
        unseen=count([r for r in solvable if r["unseen"]]),
        edits=count([r for r in solvable if r["kind"] == "edit"]),
        single_turn=count([r for r in solvable if r["kind"] != "edit"]),
        types=[
            len({r["object_type"] for r in solvable if r["success"]}),
            len({r["object_type"] for r in solvable}),
        ],
        metrics={k: [total - misses[k], total] for k, total in checks.items()},
        seconds=median(r["seconds"] for r in rows),
        cost=sum(r["cost"] for r in rows),
        median_cost=median(r["cost"] for r in rows),
        questions=sum(r["questions"] for r in rows),
        code_requests=sum(r["code_requested"] for r in rows),
        failures=dict(Counter(r["failure"] for r in rows if not r["success"])),
    )


def paired(left, right, draws=5000):
    """Cluster bootstrap. No author interval is identifiable for a single author."""

    def keyed(rows):
        data = {r["id"]: r for r in rows if r["solvable"]}
        if len(data) != sum(r["solvable"] for r in rows):
            raise ValueError("duplicate observation")
        return data

    a, b = keyed(left), keyed(right)
    if a.keys() != b.keys() or not a:
        raise ValueError("pairing mismatch")
    groups = defaultdict(list)
    for k in sorted(a):
        if a[k]["author"] != b[k]["author"]:
            raise ValueError("author mismatch")
        groups[a[k]["author"]].append(int(a[k]["success"]) - int(b[k]["success"]))

    def delta(items):
        return 100 * sum(map(sum, items)) / sum(map(len, items))

    clusters = list(groups.values())
    ci = None
    if len(clusters) > 1:
        rng = Random(1701)
        dist = sorted(delta(rng.choices(clusters, k=len(clusters))) for _ in range(draws))
        ci = [dist[int(q * draws)] for q in (0.025, 0.975)]
    return dict(n=len(a), authors=len(clusters), points=delta(clusters), ci95=ci)


def decision(results):
    """Only for complete paired sealed arms. Each model maps B2 and D to rows."""
    if not results:
        raise ValueError("missing model results")
    scores = {}
    reference = next(iter(results.values())).get("B2", [])
    for name, pair in results.items():
        if set(pair) != {"B2", "D"}:
            raise ValueError("incomplete arms")
        paired(pair["B2"], pair["D"])
        paired(reference, pair["B2"])
        for arm in pair:
            if len({r["id"] for r in pair[arm]}) != 60 or {r["id"] for r in reference} != {
                r["id"] for r in pair[arm]
            }:
                raise ValueError("different request sets")
        for arm, rows in pair.items():
            report = summary(rows)
            if report["n"] != 60 or report["solvable"][1] != 45:
                raise ValueError("incomplete panel")
            scores[name, arm] = report
    candidates = []
    hybrid = []
    for name in results:
        gap = scores[name, "D"]["solvable"][0] - scores[name, "B2"]["solvable"][0]
        if 0.05 * 45 < gap < 0.1 * 45:
            hybrid.append(name)
            continue
        route = "D" if gap >= 0.10 * 45 else "B2"
        s = scores[name, route]
        candidates.append((s["solvable"][0], s["cost"], name, route))
    actions = []
    if any(num > 0.15 * den for num, den in (s["wrong_pass"] for s in scores.values())):
        actions.append("strengthen checks before adding features")
    best = max(s["solvable"][0] for s in scores.values())
    if best < 0.4 * 45:
        actions.append("fix leading failure on development and confirm on new requests")
    if hybrid:
        return dict(
            model=None, route="hybrid development + 20 new", pending=sorted(hybrid), actions=actions
        )
    _, name, choice = min(
        (price, n, route) for x, price, n, route in candidates if best - x <= 0.05 * 45
    )
    return dict(
        model=name,
        route=choice,
        actions=actions,
        comparison=paired(results[name]["D"], results[name]["B2"]),
    )
