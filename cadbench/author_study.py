"""Collect human descriptions separately. Never use study responses for fitting."""

import argparse
from pathlib import Path

from .binding import PREVIOUS, RESULTS, WEIGHTS, predict
from .binding_eval import models, paired
from .fixtures import write_rows, write_json
from .hybrid_data import normalize, digest
from .hybrid_eval import rows, index


def select():
    selected = []
    families = set()
    pool = [
        r
        for r in rows(PREVIOUS / "scores.jsonl")
        if r["split"] == "test" and len(set(r["values"])) == len(r["values"])
    ]
    for shared in [False, True] * 6:
        candidates = [
            r
            for r in pool
            if r["family"] not in families and (len(set(r["tokens"])) < len(r["tokens"])) == shared
        ]
        r = min(candidates, key=lambda x: (len(x["tokens"]), digest(x["id"].encode())))
        families.add(r["family"])
        selected.append({k: r[k] for k in ("id", "values", "tokens", "edits")})
    return selected


def remap(r, prompt):
    _, values = normalize(prompt)
    if sorted(values) != sorted(r["values"]) or len(set(values)) != len(values):
        raise ValueError("Mention each distinct dimension exactly once, with its unit.")
    lookup = [values.index(x) for x in r["values"]]
    tokens = [f"@{lookup[int(t[1:])]}" if t.startswith("@") else t for t in r["tokens"]]
    edits = [{f"p{lookup[int(k[1:])]}": v for k, v in e.items()} for e in r["edits"]]
    return dict(tokens=tokens, edits=edits, values=values)


def gather(files, targets):
    answers = {}
    for path in files:
        for r in rows(path):
            if r.get("human_authored") is not True or r.get("consent_local_evaluation") is not True:
                raise ValueError("human authorship and local evaluation consent required")
            author = r["author_id"]
            if not isinstance(author, str) or not author.strip() or len(author) > 100:
                raise ValueError("missing or invalid author code")
            key = (author.strip(), r["id"])
            if key in answers or r["id"] not in targets:
                raise ValueError("duplicate response or unknown task")
            if not isinstance(r["prompt"], str) or not r["prompt"].strip():
                raise ValueError("empty response")
            answers[key] = r["prompt"]
    if not answers:
        raise ValueError("no responses")
    return answers


def study(files, out):
    tasks = rows(RESULTS / "study.jsonl")
    if tasks != select():
        raise ValueError("changed author study")
    targets = index(tasks)
    answers = gather(files, targets)
    parser, baseline = models(WEIGHTS)
    records = []
    for (author, key), prompt in answers.items():
        s = dict(author_id=author, id=key, previous=False, current=False)
        try:
            target = remap(targets[key], prompt)
            p = predict(parser, baseline, prompt)
        except ValueError as exc:
            s["error"] = str(exc)
        else:
            s["proposal"] = p
            for name, tokens in [("previous", p["previous"]), ("current", p["tokens"])]:
                test = paired(target, tokens)
                s[name] = test["nominal"] and test["edited"]
        records.append(s)

    def counts(group):
        return dict(
            submitted=len(group),
            unscorable=sum("error" in r for r in group),
            previous=sum(r["previous"] for r in group),
            current=sum(r["current"] for r in group),
        )

    authors = sorted({s["author_id"] for s in records})
    report = dict(
        scope="Self-attested human responses, local evaluation only. Unscorable submissions count as misses. Unanswered tasks are reported separately.",
        tasks=len(tasks),
        authors=len(authors),
        unanswered=len(tasks) * len(authors) - len(records),
        overall=counts(records),
        per_author={a: counts([r for r in records if r["author_id"] == a]) for a in authors},
        weights=digest(WEIGHTS.read_bytes()),
    )
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "responses.jsonl", records)
    write_json(out / "summary.json", report)
    print(report["overall"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    study(a.files, a.output)
