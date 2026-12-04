"""Freeze a separate author test, verify its references and compare both neural models."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import hybrid_model, hybrid_native
from .fixtures import write_json, write_rows
from .hybrid import patch
from .hybrid_data import check, digest, normalize, worker
from .hybrid_eval import RESULTS as OLD, index, nearest, read, retrieval, rows
from .hybrid_geometry import compile_graph, oracle
from .language import (
    ROOT,
    RESULTS,
    RUN,
    checked_file,
    decide,
    inspect_prompt,
    load_policy,
    original,
)

BLIND_HASH = "6784f8bf8766023e613de350528dd6c919e218a25d6f3486763ce35878899521"


def blind():
    path = RESULTS / "blind.jsonl"
    if digest(path.read_bytes()) != BLIND_HASH:
        raise ValueError("changed author test")
    data = rows(path)
    index(data)
    for r in data:
        if r["tokens"] is None:
            yield dict(r, split="unsupported")
            continue
        text, values = normalize(r["prompt"])
        yield dict(
            r,
            text=text,
            values=values,
            edits=[patch(r["edit_request"], values)],
            split="blind",
            family="/".join(t for t in r["tokens"] if not t.startswith("@")),
        )


def references(run, jobs):
    dest = run / "blind"
    dest.mkdir(parents=True, exist_ok=False)
    targets = [r for r in blind() if r["tokens"] is not None]
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        checked = list(pool.map(check, [(dest, r) for r in targets]))
    write_rows(dest / "checked.jsonl", checked)
    summary = hybrid_native.run(
        checked, dest / "native", jobs=jobs, refs=dest / "refs", batch_size=5
    )
    if summary["failed"]:
        raise ValueError("failed native reference")
    print(summary)


def verified(r, evidence):
    # Exact predictions can reuse paired geometry only when the graph AND edit agree.
    e = evidence[r["id"]]
    graph = compile_graph(r["tokens"], r["values"])
    if (
        not e["ok"]
        or e["graph_sha256"] != hybrid_native.graph_digest(graph)
        or [c["edit"] for c in e["checks"]] != [{}, *r["edits"]]
    ):
        raise ValueError("reference mismatch " + r["id"])


def compare(row):
    from .design import build, compare_shapes

    if row["tokens"] is None:
        return dict(row, matches=None, checks=None)
    targets = {}
    cache = {}
    checks = {}
    for method in ("v1", "v2", "retrieval"):
        tokens = row["v2"]["tokens"] if method == "v2" else row[method]
        key = tuple(tokens)
        if key in cache:
            checks[method] = cache[key]
            continue
        result = dict(exact=tokens == row["tokens"], nominal=False, edited=False)
        if result["exact"]:
            result.update(nominal=True, edited=True, proof="verified identical recipe")
        else:
            for field, edit in [("nominal", {}), ("edited", row["edits"][0])]:
                if field not in targets:
                    values = [edit.get(f"p{i}", v) for i, v in enumerate(row["values"])]
                    targets[field] = oracle(row["tokens"], values)
                try:
                    graph = compile_graph(tokens, row["values"])
                    shape, _ = build(graph, edit or None)
                    test = compare_shapes(targets[field], shape)
                    result[field] = test["ok"]
                    if not test["ok"]:
                        result[field + "_error"] = test["error"] or test["status"]
                except Exception as exc:
                    result[field + "_error"] = f"{type(exc).__name__} {exc}"[:200]
        cache[key] = checks[method] = result
    return dict(
        row, checks=checks, matches={k: v["nominal"] and v["edited"] for k, v in checks.items()}
    )


def summary(group):
    positive = [r for r in group if r["tokens"] is not None]
    accepted = [r for r in group if r["v2"]["accept"]]
    good = sum(bool(r["matches"] and r["matches"]["v2"]) for r in accepted)
    return dict(
        total=len(group),
        supported=len(positive),
        accepted=len(accepted),
        correct_accepted=good,
        wrong_accepted=len(accepted) - good,
        clarified=len(group) - len(accepted),
        matches={m: sum(r["matches"][m] for r in positive) for m in ("v1", "v2", "retrieval")},
        fallback_matches=sum(
            r["matches"]["v2" if r["v2"]["accept"] else "retrieval"] for r in positive
        ),
        exact={
            m: sum(r["checks"][m]["exact"] for r in positive) for m in ("v1", "v2", "retrieval")
        },
    )


def evaluate(run, jobs):
    ck = run / "model/model.pt"
    predictor, policy = load_policy(ck, run / "policy.json")
    old_ck = ROOT / "weights/hybrid.pt"
    if digest(old_ck.read_bytes()) != read(OLD / "model.json")["checkpoint_sha256"]:
        raise ValueError("changed baseline")
    baseline = hybrid_model.load(old_ck)
    fit = checked_file(run, "fit")
    report = read(run / "model/report.json")
    if (
        digest(fit.read_bytes()) != report["data_sha256"]
        or digest(ck.read_bytes()) != report["checkpoint_sha256"]
    ):
        raise ValueError("training mismatch")
    train = [r for r in rows(fit) if r["split"] == "train"]
    db = retrieval(train)
    known = {r["text"] for r in train}
    families = {r["family"] for r in train}
    evidence = index(rows(OLD / "evidence.jsonl") + rows(run / "blind/native/records.jsonl"))
    previous = index(rows(OLD / "predictions.jsonl"))
    targets = [r for r in original() if r["split"] not in ("train", "validation")] + list(blind())
    index(targets)
    tasks = []
    for r in targets:
        supported = r["tokens"] is not None
        if supported:
            verified(r, evidence)
        pred = decide(inspect_prompt(predictor, r["prompt"]), policy)
        text = pred.get("text")
        first = baseline.predict(text) if text else []
        if r["id"] in previous and first != previous[r["id"]]["tokens"]:
            raise ValueError("baseline replay drift")
        match = nearest(db, pred) if text else []
        tasks.append(
            dict(
                id=r["id"],
                split=r["split"],
                prompt=r["prompt"],
                tokens=r["tokens"],
                edit_request=r.get("edit_request"),
                reason=r.get("reason"),
                values=r.get("values"),
                edits=r.get("edits"),
                family=r.get("family"),
                seen_family=r.get("family") in families,
                seen_text=text in known,
                v1=first,
                v2=pred,
                retrieval=match,
            )
        )
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        scored = list(pool.map(compare, tasks))
    write_rows(run / "scores.jsonl", scored)
    stats = {
        s: summary([r for r in scored if r["split"] == s])
        for s in sorted({r["split"] for r in scored})
    }
    for name, subset in {
        "blind_unseen_family": [
            r for r in scored if r["split"] == "blind" and not r["seen_family"]
        ],
        "blind_shared": [
            r
            for r in scored
            if r["split"] == "blind"
            and any(r["tokens"].count(t) > 1 for t in r["tokens"] if t.startswith("@"))
        ],
        "blind_all": [r for r in scored if r["split"] in ("blind", "unsupported")],
    }.items():
        stats[name] = summary(subset)
    write_json(
        run / "summary.json",
        dict(
            blind_sha256=BLIND_HASH,
            checkpoint_sha256=policy["checkpoint_sha256"],
            scores_sha256=digest((run / "scores.jsonl").read_bytes()),
            threshold=policy["threshold"],
            seen_text={
                s: sum(r["seen_text"] for r in scored if r["split"] == s)
                for s in sorted({r["split"] for r in scored})
            },
            score_only={
                s: summary(
                    [
                        dict(
                            r,
                            v2=dict(
                                r["v2"],
                                accept=policy["threshold"] is not None
                                and r["v2"]["confidence"] >= policy["threshold"],
                            ),
                        )
                        for r in scored
                        if r["split"] == s
                    ]
                )
                for s in sorted({r["split"] for r in scored})
            },
            groups=stats,
        ),
    )
    print(stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["references", "evaluate"])
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--jobs", type=int, choices=range(1, 13), default=4)
    a = p.parse_args()
    (references if a.action == "references" else evaluate)(a.run, a.jobs)


if __name__ == "__main__":
    main()
