"""Fit frozen Gen-60 gates exclusively on the 1,000 learned development drafts.

Run collect, select, then replay. All file arguments are private.
"""

import argparse
from collections import Counter
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from formacad.eval import aligned_study, detail_study, geometry_v3, resolution, scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from formacad.solvers import gated_search as gate, precision
from scripts import check_readability as common, detail_panel as panel

N = 1000


def edit_gate(before, after):
    require(len(before) == len(after) > 0, "unpaired edit results")
    gain = sum(not a and bool(b) for a, b in zip(before, after, strict=True))
    loss = sum(bool(a) and not b for a, b in zip(before, after, strict=True))
    return dict(
        n=len(before),
        before=sum(before),
        after=sum(after),
        gain=gain,
        loss=loss,
        passed=gain >= 2 * loss and (gain - loss) * 1000 >= 5 * len(before),
    )


def question_gate(returned, held):
    n, m = len(returned), len(held)
    a, b = sum(returned), sum(held)
    return dict(
        returned=n,
        complete=a,
        held=m,
        held_complete=b,
        passed=bool(n and m and 100 * (a * m - b * n) >= 15 * n * m),
    )


def calibrate(options, policy):
    """Minimum observed threshold allowing floor(3% of complete returns) losses."""
    scores = sorted(
        max((r["mm"] for r in o["local"]), default=0.0)
        for o in options
        if o["complete"] and gate.route(o, policy, False) == "return"
    )
    if not scores:
        return 0.0, 0
    return scores[-1 - len(scores) * 3 // 100], len(scores)


def assess(options, policy, name):
    """Marginal holds only. Keep the local threshold fixed for the ablation."""
    with_kind = dict(policy, questions=[*policy["questions"], name])
    without = dict(policy, questions=[q for q in policy["questions"] if q != name])
    returned, held = [], []
    for o in options:
        if gate.route(o, without) != "return":
            continue
        target = returned if gate.route(o, with_kind) == "return" else held
        target.append(o["complete"])
    return question_gate(returned, held)


def tune_questions(options, edits):
    # At most eight predeclared combinations. Prefer enabling all independently
    # supported safeguards. In a tie prefer more returned drafts, then enum order.
    candidates = []
    for names in gate.subsets(gate.QUESTIONS):
        policy = dict(edits=edits, questions=list(names))
        threshold, n = calibrate(options, policy)
        policy["threshold_mm"] = threshold
        gates = {name: assess(options, policy, name) for name in gate.QUESTIONS}
        if not all(gates[q]["passed"] for q in names) or ("local" in names and not n):
            continue
        count = sum(gate.route(o, policy) == "return" for o in options)
        candidates.append(((len(names), count), policy, gates, n))
    _, policy, gates, n = max(candidates, key=lambda x: x[0])
    return policy, gates, n


def missing():
    return dict(
        exact=0, complete=0, verified=False, mandatory=[], uncertain=[], local=[], actions=[]
    )


def option(row, key):
    if "replay" not in row["fit"]:
        require(row["fit"].get("failure"), "incomplete replay")
        return missing()
    return row["fit"]["replay"][key]


def quantiles(values):
    return np.percentile(values, [0, 25, 50, 75, 100]).tolist() if values else []


def landings(rows, name):
    accepted = [(row, row["fit"]["addition"][name]) for row in rows if option(row, name)["actions"]]
    errors = []
    for row, _ in accepted:
        a, b = row["truth"][0], option(row, "continuous")["code"][0]
        if a[0] == b[0]:
            errors.append(
                max(
                    abs(x - y)
                    for x, y, k in zip(a[1:], b[1:], program.SPEC[a[0]], strict=True)
                    if k != "count"
                )
            )
    stats = [r for _, r in accepted]
    return dict(
        accepted=len(stats),
        faces=dict(Counter(r["face"] for r in stats)),
        kinds=dict(Counter(r["kind"] for r in stats)),
        clearance_mm=quantiles([r["clearance_mm"] for r in stats]),
        touches_outline=sum(not r["inside"] for r in stats),
        overlap=sum(r["overlap"] for r in stats),
        stock_kind_mismatch=len(stats) - len(errors),
        max_stock_error_mm=quantiles(errors),
        stock_gap_px=quantiles([r["stock_gap_px"] for r in stats]),
    )


def select(rows):
    require(
        len(rows) == N
        and all(r["panel"] == "dev" and r["origin"] == "learned" for r in rows)
        and len({r["sha"] for r in rows}) == N,
        "distinct learned development drafts required",
    )

    def exact(name):
        return [option(row, name)["exact"] for row in rows]

    edits = []
    gates = {}
    for name in gate.EDITS:
        stats = edit_gate(exact(gate.key(edits)), exact(gate.key([*edits, name])))
        gates[name] = stats
        if stats["passed"]:
            edits.append(name)
    research = {
        name: dict(gate=edit_gate(exact("continuous"), exact(name)), **landings(rows, name))
        for name in ("add", "restricted")
    }
    options = [option(row, gate.key(edits)) for row in rows]
    policy, questions, n = tune_questions(options, edits)

    def summary(name):
        cases = [option(r, name) for r in rows]
        returned = [o for o in cases if gate.route(o, policy) == "return"]
        return dict(
            n=len(cases),
            exact=sum(o["exact"] for o in cases),
            complete=sum(o["complete"] for o in cases),
            returned=len(returned),
            returned_complete=sum(o["complete"] for o in returned),
            verified=sum(o["verified"] for o in cases),
            before_local=sum(gate.route(o, policy, False) == "return" for o in cases),
            with_local=sum(gate.route(o, policy, True) == "return" for o in cases),
            complete_held_by_local=sum(
                o["complete"]
                for o in cases
                if gate.route(o, policy, False) == "return"
                and gate.route(o, policy, True) != "return"
            ),
        )

    return dict(
        policy=policy,
        edits=gates,
        questions=questions,
        calibration_complete=n,
        research=research,
        continuous=summary("continuous"),
        final=summary(gate.key(edits)),
        failures=dict(Counter(r["fit"]["failure"] for r in rows if "failure" in r["fit"])),
        addition_screen_failures=sum(
            "screen_failure" in r["fit"].get("addition", {}) for r in rows
        ),
    )


def typed(truth, code):
    result = dict(exact=0, complete=0)
    try:
        diff = scan_frame.errors(truth, code)
        result["exact"] = int(diff is not None)
        if diff is not None and scan_frame.close(diff):
            with TemporaryDirectory() as tmp:
                program.reopen(program.build(code), Path(tmp) / "check.step")
            result["complete"] = 1
    except Exception as exc:
        result["failure"] = type(exc).__name__
    return result


def decode(draft):
    try:
        return precision.decode(draft.get("passes", [None])[-1])
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError):
        return None


def collect(job):
    root, folder, name, sha = job
    path = folder / "gates" / (name + ".json")
    draft = common.read_unique(folder / (name + ".draft"))
    require(draft["sha"] == sha, "changed development draft")
    if path.exists():
        row = common.read_unique(path)
        require(row["draft"] == draft and row["sha"] == sha, "stale gate row")
        return row
    common.cool()
    meta, obs, _ = panel.read(root, name, sha)
    require(meta["panel"] == "dev", "development only")
    raw = decode(draft)
    _, info = gate.refine(raw, obs, development=True)
    cache = {}
    for option in info.get("replay", {}).values():
        token = repr(option["code"])
        if token not in cache:
            try:
                cache[token] = deadline.bounded(90, typed, meta["truth"], option["code"])
            except (TimeoutError, RuntimeError) as exc:
                cache[token] = dict(exact=0, complete=0, failure=type(exc).__name__)
        option.update(cache[token])
    row = dict(**meta, origin="learned", draft=draft, sha=sha, fit=info)
    common.freeze(path, row)
    return row


def replay(job):
    root, folder, name, sha, policy = job
    path = folder / "gated" / (name + ".json")
    if path.exists():
        row = common.read_unique(path)
        require(row["sha"] == sha and row["policy"] == policy, "stale gated result")
        return
    row = common.read_unique(folder / "gates" / (name + ".json"))
    require(row["sha"] == sha, "changed capture")
    common.cool()
    meta, obs, target = panel.read(root, name, sha)
    info = row["fit"]
    final = gate.apply(info, policy)[0] if "replay" in info else info["continuous"]
    info.pop("replay", None)
    row.update(code=final, policy=policy, decoded=decode(row["draft"]))
    cache = {}
    for stage, code, verified, questions, summary in [
        ("raw", row["decoded"], False, [], {}),
        (
            "continuous",
            info["continuous"],
            info["continuous_accepted"],
            info["continuous_unresolved"],
            info.get("continuous_score", {}),
        ),
        ("final", final, info["accepted"], info["unresolved"], info.get("final", {})),
    ]:
        token = repr(code)
        if token not in cache:
            try:
                cache[token] = deadline.bounded(150, geometry_v3.grade, meta["truth"], code, target)
            except (TimeoutError, RuntimeError) as exc:
                cache[token] = dict(failure=type(exc).__name__)
        score = cache[token]
        features = detail_study.features(
            meta["truth"], code if score.get("executable") else None, float(obs["pitch_mm"])
        )
        row[stage] = dict(
            score,
            features=features,
            types=resolution.features(
                meta["truth"], code if score.get("executable") else None, float(obs["pitch_mm"])
            ),
            threshold=summary.get("worst"),
            unresolved=questions,
            decision=aligned_study.decision(verified, questions),
        )
        if stage != "raw":
            prefix = "continuous_" if stage == "continuous" else ""
            for variant in ("with_local", "without_local"):
                row[stage][variant] = info[prefix + variant] if verified else "refuse"
    common.freeze(path, row)


def run(root, action, workers):
    folder = root / "scores" / "base5900"
    seal = common.read_unique(root / "dev.json")
    require(set(seal) == {panel.key("dev", i) for i in range(N)}, "incomplete development")
    jobs = [(root, folder, name, seal[name]) for name in sorted(seal)]
    if action == "collect":
        common.folder(folder / "gates")
        for _ in common.pooled(collect, jobs, workers, common.warm):
            pass
    elif action == "select":
        rows = []
        for _, _, name, sha in jobs:
            row = common.read_unique(folder / "gates" / (name + ".json"))
            require(
                row["sha"] == sha
                and row["draft"] == common.read_unique(folder / (name + ".draft")),
                "changed learned prediction",
            )
            rows.append(row)
        result = select(rows)
        result["panel"] = panel.binding(seal)
        result["rows"] = panel.binding(
            {name: common.digest(folder / "gates" / (name + ".json")) for name in seal}
        )
        common.freeze(root / "gates.json", result)
        print(result)
    else:
        common.folder(folder / "gated")
        result = common.read_unique(root / "gates.json")
        require(
            result["panel"] == panel.binding(seal)
            and result["rows"]
            == panel.binding(
                {name: common.digest(folder / "gates" / (name + ".json")) for name in seal}
            ),
            "changed development replay",
        )
        for _ in common.pooled(
            replay, [(*j, result["policy"]) for j in jobs], workers, common.warm
        ):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("collect", "select", "replay"))
    parser.add_argument("--workers", type=int, default=2)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
