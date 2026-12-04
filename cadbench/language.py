"""Language experiment. Keep the original hybrid weights, targets and splits frozen."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch

from . import hybrid_model as model
from .fixtures import write_json, write_rows
from .hybrid import describe, export_request, patch
from .hybrid_data import digest, normalize
from .hybrid_eval import RESULTS as OLD, admitted, read, rows
from .hybrid_geometry import compile_graph

ROOT = OLD.parents[1]
RESULTS = ROOT / "results/language"
RUN = ROOT / "runs/language"
WEIGHTS = ROOT / "weights/language.pt"
BLOCK = set(
    "without except not omit maybe unspecified optional thread threaded tapped countersink countersunk counterbore chamfer fillet rounded angled slotted slot offset asymmetric arbitrary variable tolerance approximate roughly".split()
)


def original():
    return admitted((OLD / "requests.jsonl").read_bytes(), read(OLD / "review.json"))


def verify_variant(parent, r):
    order = r["permutation"]
    if sorted(order) != list(range(len(parent["values"]))):
        raise ValueError("invalid permutation")
    if normalize(r["prompt"]) != (r["text"], r["values"]) or r["values"] != [
        parent["values"][i] for i in order
    ]:
        raise ValueError("measurement drift")
    restored = ["@" + str(order[int(t[1:])]) if t.startswith("@") else t for t in r["tokens"]]
    edit = patch(r["edit_request"], r["values"])
    if (
        restored != parent["tokens"]
        or [edit] != r["edits"]
        or [{f"p{order[int(k[1:])]}": v for k, v in edit.items()}] != parent["edits"]
    ):
        raise ValueError("recipe or edit drift")


def prepare(out):
    from .language_data import augment

    base = original()
    families = sorted({r["family"] for r in base if r["split"] == "validation"})
    calibration = set(families[::2])
    reserved = {r["text"] for r in base if r["split"] not in ("train", "validation")}
    used = {}
    groups = {"fit": [], "calibration": []}
    skipped = 0
    for i, parent in enumerate(base):
        if parent["split"] not in ("train", "validation"):
            continue
        dest = "calibration" if parent["family"] in calibration else "fit"
        seen = set()
        for j in range(5):
            r = (
                augment(parent, 730000 + i * 10 + j)
                if j
                else dict(parent, permutation=list(range(len(parent["values"]))))
            )
            verify_variant(parent, r)
            text = r["text"]
            if (j and text in reserved) or text in seen:
                if not j:
                    raise ValueError("baseline overlap")
                skipped += 1
                continue
            seen.add(text)
            label = (dest, r["split"], r["tokens"])
            if used.setdefault(text, label) != label:
                raise ValueError("ambiguous or overlapping normalized language")
            groups[dest].append(
                dict(
                    r,
                    id=parent["id"] + "_" + str(j),
                    parent=parent["id"],
                    source="local hybrid language experiment",
                    training_approved=False,
                )
            )
    out.mkdir(parents=True, exist_ok=False)
    for name, group in groups.items():
        write_rows(out / (name + ".jsonl"), group)
    write_json(
        out / "manifest.json",
        dict(
            scope="Local language experiment only. Rewordings inherit the reviewed parent and split. Calibration never enters fitting.",
            base_sha256=digest((OLD / "requests.jsonl").read_bytes()),
            calibration_families=sorted(calibration),
            skipped=skipped,
            counts=dict(Counter(r["split"] for r in groups["fit"])),
            calibration=len(groups["calibration"]),
            distinct_training_texts=len(
                {r["text"] for r in groups["fit"] if r["split"] == "train"}
            ),
            reordered_training=sum(
                r["permutation"] != sorted(r["permutation"])
                for r in groups["fit"]
                if r["split"] == "train"
            ),
            hashes={k: digest((out / (k + ".jsonl")).read_bytes()) for k in groups},
        ),
    )


def inspect_prompt(predictor, prompt):
    try:
        text, values = normalize(prompt)
        logits = predictor.scores([text])[0]
        tokens = model.decode(*logits)
    except ValueError as exc:
        return dict(
            tokens=[],
            confidence=0.0,
            issues=[f"Please restate the dimensions with a unit on each value ({exc})."],
        )
    labels = model.parse(tokens, len(values))
    # Weakest selected operation or pointer, including absent positions.
    scores = np.concatenate(
        [softmax(x, axis=1)[np.arange(len(y)), y] for x, y in zip(logits, labels, strict=True)]
    )
    weakest = int(scores.argmin())
    confidence = float(scores[weakest])
    regions = ("base shape", "center feature", "pair on an axis", "four-position pattern")
    if weakest < 4:
        op = model.OPS[labels[0][weakest]] or "none"
        question = f"What should the {regions[weakest]} be? My current interpretation is {op}."
    else:
        slot = weakest - 4
        zone = max(i for i, start in enumerate(model.START) if start <= slot)
        ref = labels[1][slot] - 1
        if ref >= 0:
            tied = labels[1].count(ref) > 1
            question = (
                f"Which dimension controls the {regions[zone]}? I assigned @{ref} ({values[ref]:g} mm)"
                + (" and linked it across features." if tied else ".")
            )
        else:
            question = f"Does the {regions[zone]} need another dimension or a different operation?"
    words = {w for w in text.split() if not w.startswith("@")}
    unknown = sorted(words - set(predictor.vocab))
    issues = []
    if words & BLOCK:
        issues.append(
            "Please resolve or remove unsupported instructions involving "
            + ", ".join(sorted(words & BLOCK))
            + "."
        )
    if unknown:
        issues.append(
            "Please rephrase unfamiliar terms ("
            + ", ".join(unknown)
            + ") and state each feature and its dimensions explicitly."
        )
    try:
        compile_graph(tokens, values)
    except ValueError as exc:
        issues.append(f"Please check sizes, clearances and feature placement ({exc}).")
    return dict(
        text=text,
        values=values,
        tokens=tokens,
        operations=describe(tokens, values),
        confidence=confidence,
        question=question,
        issues=issues,
    )


def choose(records):
    # Search a fixed grid on disjoint calibration families. None disables acceptance.
    candidates = []
    for threshold in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99, 0.995, 0.999]:
        keep = [r for r in records if not r["issues"] and r["confidence"] >= threshold]
        correct = sum(r["exact"] for r in keep)
        candidates.append(dict(threshold=threshold, accepted=len(keep), correct=correct))
    feasible = [
        x for x in candidates if x["accepted"] >= 40 and x["correct"] >= 0.98 * x["accepted"]
    ]
    return dict(
        threshold=feasible[0]["threshold"] if feasible else None,
        grid=candidates,
        total=len(records),
    )


def decide(result, policy):
    issues = list(result["issues"])
    threshold = policy["threshold"]
    if threshold is None or result["confidence"] < threshold:
        issues.append(
            result.get(
                "question",
                "Please confirm the stock, feature positions and which dimensions should change together.",
            )
        )
    return dict(result, issues=issues, accept=not issues)


def checked_file(out, key):
    path = out / (key + ".jsonl")
    if digest(path.read_bytes()) != read(out / "manifest.json")["hashes"][key]:
        raise ValueError("changed language data")
    return path


def calibrate(out):
    torch.set_num_threads(1)
    ck = out / "model/model.pt"
    predictor = model.load(ck)
    records = []
    for r in rows(checked_file(out, "calibration")):
        pred = inspect_prompt(predictor, r["prompt"])
        records.append(dict(id=r["id"], exact=pred["tokens"] == r["tokens"], **pred))
    write_rows(out / "calibration-scores.jsonl", records)
    policy = dict(
        **choose(records),
        checkpoint_sha256=digest(ck.read_bytes()),
        score="minimum selected marginal softmax, not a probability of correctness",
    )
    write_json(out / "policy.json", policy)
    print(policy)


def load_policy(ck, policy_path):
    policy = read(policy_path)
    if digest(ck.read_bytes()) != policy["checkpoint_sha256"]:
        raise ValueError("policy and weights differ")
    torch.set_num_threads(1)
    return model.load(ck), policy


def explain(operation):
    """Expand compiler names so a reviewer can check the actual placement and cut direction."""
    name, dimensions = operation.split(None, 1)
    names = {
        "plate": "Rectangular plate",
        "disk": "Circular disk",
        "bore": "Center through hole",
        "square": "Center square through opening",
        "boss": "Raised center boss",
        "pocket": "Blind circular pocket at center",
        "xholes": "Two through holes at ±quarter width on X",
        "yholes": "Two through holes at ±quarter depth on Y",
        "xposts": "Two raised posts at ±quarter width on X",
        "yposts": "Two raised posts at ±quarter depth on Y",
        "corners": "Four through holes at ±quarter width and ±quarter depth",
        "studs": "Four raised posts at ±quarter width and ±quarter depth",
    }
    return f"{names[name]} — {dimensions}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "train", "calibrate", "predict"])
    p.add_argument("prompt", nargs="?")
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    p.add_argument("--policy", type=Path, default=RESULTS / "policy.json")
    p.add_argument("--output", type=Path)
    p.add_argument("--edit", action="append", default=[])
    p.add_argument(
        "--json",
        action="store_true",
        help="print the proposed interpretation for manual review, without exporting",
    )
    a = p.parse_args()
    if a.json and (a.action != "predict" or a.output):
        p.error("--json requires predict without --output")
    if a.action == "prepare":
        prepare(a.run)
    elif a.action == "train":
        model.train(checked_file(a.run, "fit"), a.run / "model", threads=4, epochs=24)
    elif a.action == "calibrate":
        calibrate(a.run)
    else:
        if not a.prompt or (a.edit and not a.output):
            p.error("provide a prompt and use --output for edits")
        predictor, policy = load_policy(a.checkpoint, a.policy)
        result = decide(inspect_prompt(predictor, a.prompt), policy)
        if a.json:
            print(json.dumps(result, indent=2))
            if not result["accept"]:
                raise SystemExit(2)
            return
        print(*(explain(op) for op in result.get("operations", [])), sep="\n")
        print(
            f"Decision score {result['confidence']:.4f}. Check the proposed dimensions and fixed quarter-span placement."
        )
        if not result["accept"]:
            print("Clarification needed. No files written.", *result["issues"], sep="\n")
            raise SystemExit(2)
        print(
            "Review the proposed operations before use. The policy can accept wrong dimensions even at high scores. Export checks verify the proposed shape only."
        )
        if a.output:
            try:
                export_request(dict(result, prompt=a.prompt), a.edit, a.output)
            except (ValueError, OSError) as exc:
                p.error(str(exc))
            print("Verified export", a.output / "part.FCStd")


if __name__ == "__main__":
    main()
