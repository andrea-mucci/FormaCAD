"""Compare the clause model and whole-prompt fallback, including edited geometry."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse

from .binding import load, predict, ROOT, PREVIOUS
from .fixtures import write_rows, write_json
from .hybrid_data import digest, worker
from .hybrid_eval import read, rows, index, RESULTS as OLD
from .language import load_policy
from .language_eval import verified, compare


def models(path):
    return load(path), load_policy(ROOT / "weights/language.pt", PREVIOUS / "policy.json")[0]


def paired(r, tokens):
    # Reuse the existing independent two-state evaluator with a single candidate.
    return compare(dict(r, v1=tokens, v2=dict(tokens=tokens), retrieval=tokens))["checks"]["v2"]


def assess(task):
    r, p = task
    result = dict(id=r["id"], split=r["split"], proposal=p, previous_match=None, match=None)
    if r["tokens"] is None:
        return result
    if p["tokens"] == r["v2"]["tokens"]:
        test = r["checks"]["v2"]
    else:
        test = paired(r, p["tokens"])
    return dict(
        result,
        previous_match=r["matches"]["v2"],
        match=test["nominal"] and test["edited"],
        checks=test,
    )


def stats(group):
    labeled = [s for s in group if s["match"] is not None]
    local = [s for s in group if s["proposal"]["local"]["tokens"]]
    agree = [s for s in group if s["proposal"]["agreement"]]
    return dict(
        total=len(group),
        supported=len(labeled),
        previous=sum(s["previous_match"] for s in labeled),
        matched=sum(s["match"] for s in labeled),
        exact=sum(s["checks"]["exact"] for s in labeled),
        gains=sum(s["match"] and not s["previous_match"] for s in labeled),
        losses=sum(s["previous_match"] and not s["match"] for s in labeled),
        local=len(local),
        local_correct=sum(bool(s["match"]) for s in local),
        agree=len(agree),
        agree_wrong=sum(not s["match"] for s in agree),
    )


def run(path, out, jobs):
    parser, baseline = models(path)
    if (
        digest((PREVIOUS / "scores.jsonl").read_bytes())
        != read(PREVIOUS / "summary.json")["scores_sha256"]
    ):
        raise ValueError("changed comparison set")
    targets = rows(PREVIOUS / "scores.jsonl")
    evidence = index(rows(OLD / "evidence.jsonl") + rows(PREVIOUS / "native.jsonl"))
    tasks = []
    for r in targets:
        if r["tokens"] is not None:
            verified(r, evidence)
        proposal = predict(parser, baseline, r["prompt"])
        if proposal["previous"] != r["v2"]["tokens"]:
            raise ValueError("baseline drift")
        tasks.append((r, proposal))
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        scores = list(pool.map(assess, tasks))
    groups = {
        k: [s for s in scores if s["split"] == k] for k in sorted({r["split"] for r in scores})
    }
    by_id = index(targets)
    groups["blind_shared"] = [
        s
        for s in groups["blind"]
        if len(set(by_id[s["id"]]["tokens"])) != len(by_id[s["id"]]["tokens"])
    ]
    report = {k: stats(v) for k, v in groups.items()}
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "scores.jsonl", scores)
    write_json(
        out / "summary.json",
        dict(
            groups=report,
            weights=digest(path.read_bytes()),
            scores=digest((out / "scores.jsonl").read_bytes()),
        ),
    )
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "weights/binding.pt")
    p.add_argument("--output", type=Path, default=Path("runs/binding-eval"))
    p.add_argument("--jobs", type=int, default=3, choices=range(1, 13))
    a = p.parse_args()
    run(a.checkpoint, a.output, a.jobs)
