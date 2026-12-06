"""Train optional question advisers on indexed historical CAD prose."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

import torch

from . import human4 as h, human4_source as src, human5, human7, human7_joint
from .hybrid_native import require

OUT = h.ROOT / "results/gen9/human.json"
WEIGHTS = h.ROOT / "weights/human9.pt"
PINS = Path(__file__).with_name("human9_occt.json")

# Pinned CadQuery 2.1 line ranges, curated for the dominant operation.
TRAIN = {
    "doc/quickstart.rst": dict(
        hole=[32, (37, 38), 73, 115, (124, 125), 127, 159, (161, 162), (173, 175), 177, (181, 184)],
        fillet=[(190, 191), 216],
    ),
    "doc/designprinciples.rst": dict(hole=[34, (38, 39)]),
    "doc/primer.rst": dict(hole=[97]),
    "cadquery/cq.py": dict(
        shell=[1109],
        hole=[(1428, 1430), (2234, 2235), 2509, 2526, 2581, 2629],
        mirror=[1965],
        extrusion=[2284, (2678, 2681)],
        sweep=[2831],
    ),
    "cadquery/occ_impl/shapes.py": dict(mirror=[515], fillet=[1922], chamfer=[1941], sweep=[2558]),
    "tests/test_cadquery.py": dict(loft=[370], hole=[1254, 1449, 1847, 2757], mirror=[1727]),
}


def additions(repo):
    for path, labels in TRAIN.items():
        data = src.git(repo, "show", src.REV + ":" + path)
        lines, owners = data.decode().splitlines(), src.blame(repo, path)
        require(len(lines) == len(owners), "Incomplete attribution")
        for label, spans in labels.items():
            for span in spans:
                a, b = (span, span) if isinstance(span, int) else span
                require(1 <= a <= b <= len(lines), "Invalid line range")
                raw = " ".join(re.sub(r"^#\s*", "", s.strip()) for s in lines[a - 1 : b])
                text = re.sub(r":py:meth:`(?:cadquery\.Workplane\.)?([^`]+)`", r"\1", raw)
                text = re.sub(r"^(?::[^:]+:|\d+\.|\*\*Line \d+\*\*)\s*", "", text)
                text = " ".join(text.replace("*", "").strip('"').removesuffix("::").split())
                yield dict(
                    text=text,
                    label=label,
                    split="train",
                    path=path,
                    lines=[a, b],
                    authors=[dict(commit=c, author=n) for c, n in sorted(set(owners[a - 1 : b]))],
                    file_sha256=src.digest(data),
                    text_sha256=src.digest(text.encode()),
                )


def held(folder):
    for path, spec in json.loads(PINS.read_text()).items():
        lines = human7.read(path, folder, spec["sha256"])
        notices = [s[3:] for s in lines[:8] if s.startswith(("// Created ", "// Copyright "))]
        require(any("OPEN CASCADE SAS" in s for s in notices), "Missing attribution")
        for label, spans in spec["labels"].items():
            for a, b in spans:
                text = human7.extract(lines, a, b)
                yield dict(
                    text=text,
                    label=label,
                    split="new_occt",
                    path=path,
                    lines=[a, b],
                    file_notice=notices,
                    file_sha256=spec["sha256"],
                    text_sha256=src.digest(text.encode()),
                )


def corpus(repo, freecad=None, occt=None):
    rows = human7_joint.corpus(repo, freecad, occt) + list(additions(repo)) + list(held(occt))
    owners = {}
    seen = set()
    for r in rows:
        key = tuple(re.findall("[a-z0-9]+", r["text"].lower()))
        require(key and key not in seen, f"Duplicate passage {r['path']} {r['lines']}")
        seen.add(key)
        for field in ("path", "file_sha256"):
            require(owners.setdefault((field, r[field]), r["split"]) == r["split"], "Shared source")
    training_keys = [
        re.findall("[a-z0-9]+", r["text"].lower()) for r in rows if r["split"] == "train"
    ]
    for r in rows:
        if r["split"] == "new_occt":
            words = re.findall("[a-z0-9]+", r["text"].lower())
            require(
                all(SequenceMatcher(None, words, t).ratio() <= 0.65 for t in training_keys),
                "Near duplicate in new evaluation",
            )
    return rows


def training(repo, freecad=None, occt=None):
    return [r for r in corpus(repo, freecad, occt) if r["split"] == "train"]


def examples(rows, mask):
    require(rows and all(r["split"] == "train" for r in rows), "Training split only")
    pairs = [dict(text=r["text"], label=r["label"]) for r in rows]
    if mask:
        for r in rows:
            masked = human5.NAMES.sub(" ", r["text"])
            if masked != r["text"] and any(h.grams(masked)):
                pairs.append(dict(text=masked, label=r["label"]))
    return pairs


def evaluate(rows, models):
    totals = {}
    decisions = []
    for r in rows:
        require(r["split"] != "train", "Evaluation split only")
        group = totals.setdefault(r["split"], dict(n=0, models={}))
        group["n"] += 1
        result = {}
        for name, model in models.items():
            pred = model.predict(r["text"])
            masked = model.predict(human5.NAMES.sub(" ", r["text"]))
            result[name] = dict(label=pred["label"], offer=pred["offer"], masked=masked["label"])
            counts = group["models"].setdefault(
                name, dict(correct=0, offered_correct=0, offered_wrong=0, masked_correct=0)
            )
            ok = pred["label"] == r["label"]
            counts["correct"] += ok
            counts["masked_correct"] += masked["label"] == r["label"]
            if pred["offer"]:
                counts["offered_correct" if ok else "offered_wrong"] += 1
        decisions.append(
            dict(text_sha256=r["text_sha256"], expected=r["label"], split=r["split"], models=result)
        )
    return totals, decisions


def run(repo, freecad, occt, weights, out, verify):
    torch.set_num_threads(1)
    rows = corpus(repo, freecad, occt)
    added = list(additions(repo))
    new_ids = {r["text_sha256"] for r in added}
    train = [r for r in rows if r["split"] == "train"]
    old = [r for r in train if r["text_sha256"] not in new_ids]
    models = dict(gen5=h.load(human5.WEIGHTS), gen7=h.load(human7.WEIGHTS))
    sizes = {}
    for name, data, mask in [
        ("old_masked", old, True),
        ("expanded", train, False),
        ("expanded_masked", train, True),
    ]:
        pairs = examples(data, mask)
        sizes[name] = len(pairs)
        checkpoint = h.fit(pairs)
        models[name] = h.Adviser(checkpoint)
        if name == "expanded":
            if verify:
                saved = torch.load(weights, map_location="cpu", weights_only=True)
                require(
                    saved["cues"] == checkpoint["cues"]
                    and all(
                        torch.allclose(saved["state"][k], v, rtol=1e-4, atol=1e-6)
                        for k, v in checkpoint["state"].items()
                    ),
                    "Refit differs",
                )
            else:
                weights.parent.mkdir(parents=True, exist_ok=True)
                with weights.open("xb") as f:
                    torch.save(checkpoint, f)
    totals, decisions = evaluate([r for r in rows if r["split"] != "train"], models)
    report = dict(
        cadquery_revision=src.REV,
        occt_revision=human7.REV,
        previous_manifest_sha256=src.digest(human7.OUT.read_bytes()),
        weights_sha256=src.digest(weights.read_bytes()),
        released="expanded",
        baseline_sha256={
            v: src.digest(p.read_bytes())
            for v, p in [("gen5", human5.WEIGHTS), ("gen7", human7.WEIGHTS)]
        },
        training_sha256=src.digest(
            json.dumps([(r["text_sha256"], r["label"]) for r in train]).encode()
        ),
        seed=h.SEED,
        train=len(train),
        added=len(added),
        train_counts=dict(Counter(r["label"] for r in train)),
        training_examples=sizes,
        totals=totals,
        decisions=decisions,
        sources=[
            {k: v for k, v in r.items() if k != "text"}
            for r in rows
            if r["text_sha256"] in new_ids or r["split"] == "new_occt"
        ],
    )
    if verify:
        require(json.loads(out.read_text()) == report, "Historical results changed")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x") as f:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write("\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("--freecad", type=Path)
    p.add_argument("--occt", type=Path)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.repo, a.freecad, a.occt, a.weights, a.output, a.verify)
