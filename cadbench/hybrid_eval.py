"""Admission, paired scoring and a nearest-prompt baseline for the hybrid experiment."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

from .fixtures import write_json, write_rows
from .hybrid_data import digest, normalize, samples, worker
from .hybrid_geometry import compile_graph
from .hybrid import patch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/hybrid"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def index(records):
    d = {r["id"]: r for r in records}
    if len(d) != len(records):
        raise ValueError("duplicate IDs")
    return d


def admitted(data, review):
    if digest(data) != review["sha256"] or review["scope"] != "local hybrid experiment only":
        raise ValueError("unreviewed training input")
    records = list(map(json.loads, data.splitlines()))
    index(records)
    generated = list(samples())
    if records[: len(generated)] != generated:
        raise ValueError("expected exact seeded synthetic requests")
    if any(r["split"] != "challenge" for r in records[len(generated) :]):
        raise ValueError("unexpected additional training input")
    fitting = [r for r in records if r["split"] == "train"]
    if digest("\n".join(r["id"] for r in fitting).encode()) != review["fit_ids_sha256"]:
        raise ValueError("changed training IDs")
    return records


def checked_input(data, challenge):
    """Require completed independent checks and hash-linked references before fitting."""
    combined = []
    for root in (data, challenge):
        requests = rows(root / "requests.jsonl")
        for r, c in zip(requests, rows(root / "checked.jsonl"), strict=True):
            if any(c[k] != v for k, v in r.items()) or len(c["checks"]) != 2:
                raise ValueError("incomplete checks")
            if (
                normalize(r["prompt"]) != (r["text"], r["values"])
                or [patch(r["edit_request"], r["values"])] != r["edits"]
            ):
                raise ValueError("measurement or edit drift")
            if c["graph"] != compile_graph(r["tokens"], r["values"]):
                raise ValueError("graph drift")
            if r["training_approved"] is not False:
                raise ValueError("unexpected broad approval")
            refs = root / "refs" / r["id"]
            if c["brep_sha256"] != [
                digest((refs / f).read_bytes()) for f in ("nominal.brep", "edit-0.brep")
            ]:
                raise ValueError("changed geometry reference")
        combined.extend(requests)
    raw = (data / "requests.jsonl").read_bytes() + (challenge / "requests.jsonl").read_bytes()
    admitted(raw, read(RESULTS / "review.json"))
    if len({r["prompt"] for r in combined}) != len(combined):
        raise ValueError("duplicate full prompt")
    return raw


def assemble(data, challenge, out):
    out.write_bytes(checked_input(data, challenge))


def vector(text):
    words = text.split()
    c = Counter(words)
    c.update(zip(words, words[1:]))
    norm = math.sqrt(sum(v * v for v in c.values()))
    return {k: v / norm for k, v in c.items()}


def retrieval(training):
    by_size = defaultdict(dict)
    for r in training:
        by_size[len(r["values"])].setdefault(r["text"], r["tokens"])
    return {
        n: [(vector(t), tokens) for t, tokens in examples.items()]
        for n, examples in by_size.items()
    }


def nearest(db, row):
    v = vector(row["text"])
    candidates = db.get(len(row["values"]), [])
    if not candidates:
        return []
    return max(candidates, key=lambda item: sum(w * item[0].get(k, 0) for k, w in v.items()))[1]


def score(tokens, r, refs):
    from .design import build, compare_shapes
    from .phase1 import read_shape
    from .hybrid_model import valid

    result = dict(
        grammar=valid(tokens, len(r["values"])),
        exact=tokens == r["tokens"],
        nominal=False,
        edited=False,
        both=False,
        valid_solid=False,
    )
    if not result["grammar"]:
        return dict(result, reason="invalid structure")
    # An identical ordered recipe, numeric array and edit compile to the very same
    # checked graph. Any difference requires actual solid comparison, even if small.
    if result["exact"]:
        return dict(
            result,
            nominal=True,
            edited=True,
            both=True,
            valid_solid=True,
            proof="identical checked recipe",
        )
    try:
        graph = compile_graph(tokens, r["values"])
        for field, filename, edit in [
            ("nominal", "nominal.brep", None),
            ("edited", "edit-0.brep", r["edits"][0]),
        ]:
            target = read_shape(refs / filename)
            actual, _ = build(graph, edit)
            if field == "nominal":
                result["valid_solid"] = True
            check = compare_shapes(target, actual)
            result[field] = check["ok"]
            if not check["ok"]:
                result.setdefault("reason", check["error"] or check["status"])
        result["both"] = result["nominal"] and result["edited"]
        result["proof"] = "shape comparison"
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__} {exc}"[:180]
    return result


def evaluate_one(task):
    r, refs, methods = task
    cache = {}
    results = {}
    for key, tokens in methods.items():
        if tuple(tokens) not in cache:
            cache[tuple(tokens)] = score(tokens, r, refs)
        results[key] = dict(tokens=tokens, **cache[tuple(tokens)])
    return dict(id=r["id"], split=r["split"], family=r["family"], results=results)


def replay(raw, checkpoint, report, predictions):
    import torch
    from .hybrid_model import evaluate as infer, load, rows_by_split

    if (
        digest(raw) != report["data_sha256"]
        or digest(checkpoint.read_bytes()) != report["checkpoint_sha256"]
    ):
        raise ValueError("model provenance mismatch")
    torch.set_num_threads(report["threads"])
    predictor = load(checkpoint)
    remaining = predictions.copy()
    for split, group in rows_by_split(raw).items():
        if split == "train":
            continue
        predicted, counts = infer(predictor, group)
        if counts != report["metrics"][split]:
            raise ValueError("metric mismatch " + split)
        for pred in predicted:
            if remaining.pop(pred["id"], None) != pred:
                raise ValueError("prediction mismatch " + pred["id"])
    if remaining:
        raise ValueError("unexpected predictions")


def evaluate(data, challenge, model, out, jobs):
    for directory in (data, challenge):
        native = index(rows(directory[1] / "records.jsonl"))
        checked = index(rows(directory[0] / "checked.jsonl"))
        if native.keys() != checked.keys():
            raise ValueError("missing native evidence")
        for key, c in checked.items():
            n = native[key]
            if not n["ok"] or [x["edit"] for x in n["checks"]] != [{}, *c["edits"]]:
                raise ValueError("unverified target " + key)
            if read(directory[1] / key / "design.json") != c["graph"]:
                raise ValueError("native graph mismatch")
            for probe in n["checks"]:
                if digest((directory[1] / key / probe["step"]).read_bytes()) != probe["sha256"]:
                    raise ValueError("changed STEP")
    raw = checked_input(data[0], challenge[0])
    all_rows = list(map(json.loads, raw.splitlines()))
    report = read(model / "report.json")
    predictions = index(rows(model / "predictions.jsonl"))
    replay(raw, model / "model.pt", report, predictions)
    training = [r for r in all_rows if r["split"] == "train"]
    db = retrieval(training)
    known = {r["text"] for r in training}
    tasks = []
    for r in all_rows:
        if r["split"] == "train":
            continue
        pred = predictions.pop(r["id"])
        refs = (challenge if r["split"] == "challenge" else data)[0] / "refs" / r["id"]
        tasks.append(
            (
                r,
                refs,
                dict(
                    constrained=pred["tokens"],
                    independent=pred["unconstrained"],
                    retrieval=nearest(db, r),
                ),
            )
        )
    if predictions:
        raise ValueError("unexpected predictions")
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        scored = list(pool.map(evaluate_one, tasks))
    write_rows(out / "scores.jsonl", scored)
    summary = {}
    for split in sorted({r["split"] for r in scored}):
        group = [r for r in scored if r["split"] == split]
        summary[split] = dict(
            total=len(group),
            families=len({r["family"] for r in group}),
            seen_normalized_text=sum(r["text"] in known for r in all_rows if r["split"] == split),
        )
        for method in ("constrained", "independent", "retrieval"):
            summary[split][method] = {
                k: sum(r["results"][method][k] for r in group)
                for k in ("grammar", "valid_solid", "exact", "nominal", "edited", "both")
            }
        if summary[split]["constrained"]["exact"] != report["metrics"][split].get("exact", 0):
            raise ValueError("inconsistent model score")
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["assemble", "train", "evaluate"])
    p.add_argument("--data", type=Path, default=Path("runs/hybrid-data"))
    p.add_argument("--challenge", type=Path, default=Path("runs/hybrid-challenge"))
    p.add_argument("--native", type=Path, default=Path("runs/hybrid-native"))
    p.add_argument("--challenge-native", type=Path, default=Path("runs/challenge-native"))
    p.add_argument("--input", type=Path, default=Path("runs/hybrid.jsonl"))
    p.add_argument("--model", type=Path, default=Path("runs/hybrid-model"))
    p.add_argument("--output", type=Path, default=Path("runs/hybrid-scores"))
    p.add_argument("--jobs", type=int, default=3, choices=range(1, 13))
    a = p.parse_args()
    if a.action == "assemble":
        assemble(a.data, a.challenge, a.input)
    elif a.action == "train":
        from .hybrid_model import train

        admitted(a.input.read_bytes(), read(RESULTS / "review.json"))
        train(a.input, a.model, threads=a.jobs)
    else:
        evaluate((a.data, a.native), (a.challenge, a.challenge_native), a.model, a.output, a.jobs)


if __name__ == "__main__":
    main()
