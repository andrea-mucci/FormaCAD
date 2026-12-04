"""Refit the optional question adviser with historical Open CASCADE documentation."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from urllib.request import urlopen

import torch

from . import human4 as h, human4_source as source, human5
from .hybrid_native import require

REV = "628c0211d53c7fe1036a85e7a7b2b067c9c50f7a"
OUT = h.ROOT / "results/gen7/human/source.json"
WEIGHTS = h.ROOT / "weights/human7.pt"
PINS = Path(__file__).with_name("human7_occt.json")


def read(path, folder, digest):
    if folder is None:
        url = f"https://raw.githubusercontent.com/Open-Cascade-SAS/OCCT/{REV}/{path}"
        with urlopen(url, timeout=30) as response:
            data = response.read()
    else:
        data = (folder / path).read_bytes()
    require(source.digest(data) == digest, f"Use unchanged OCCT 7.5.0 bytes for {path}")
    return data.decode().splitlines()


def extract(lines, start, stop):
    span = lines[start - 1 : stop]
    require(
        1 <= start <= stop <= len(lines) and all(s.strip().startswith("//!") for s in span),
        "Expected documentation lines",
    )
    return " ".join(" ".join(s.strip()[3:] for s in span).split())


def occt(folder):
    for path, spec in json.loads(PINS.read_text()).items():
        lines = read(path, folder, spec["sha256"])
        attribution = [s[3:] for s in lines[:8] if s.startswith(("// Created ", "// Copyright "))]
        require(attribution and "OPEN CASCADE SAS" in attribution[-1], "Missing source notice")
        for label, spans in spec["labels"].items():
            for a, b in spans:
                text = extract(lines, a, b)
                yield dict(
                    text=text,
                    label=label,
                    lines=[a, b],
                    path=path,
                    split=spec["split"],
                    file_notice=attribution,
                    file_sha256=spec["sha256"],
                    text_sha256=source.digest(text.encode()),
                )


def validate(old, new):
    seen = set()
    owners = {}
    for r in old + new:
        key = tuple(re.findall("[a-z0-9]+", r["text"].lower()))
        require(key and key not in seen, "Duplicate or empty wording")
        seen.add(key)
        for k in ["path", "file_sha256"]:
            require(
                owners.setdefault((k, r[k]), r["split"]) == r["split"], "File shared across splits"
            )
        require(r["label"] in h.LABELS, "Unknown operation")
    require({r["split"] for r in new} == {"train", "occt_test"}, "Expected two OCCT splits")


def run(repo, freecad, folder, out, weights, verify):
    torch.set_num_threads(1)
    old = human5.records(repo, freecad)
    frozen = json.loads(human5.OUT.read_text())["rows"]
    require(
        [(r["split"], r["label"], r["text_sha256"]) for r in old]
        == [(r["split"], r["label"], r["text_sha256"]) for r in frozen],
        "Historical split changed",
    )
    new = list(occt(folder))
    validate(old, new)
    train = [r for r in old + new if r["split"] == "train"]
    checkpoint = h.fit(train)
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
        torch.save(checkpoint, weights)
    models = dict(gen5=h.load(human5.WEIGHTS), gen7=h.load(weights))
    scores = human5.evaluate(old, models)
    # Reuse the same metrics without pooling the new test with historical scores.
    test = [r | dict(split="test") for r in new if r["split"] == "occt_test"]
    scores["occt_test"] = human5.evaluate(test, models)["test"]
    summary = dict(
        train=len(train),
        added=len(train) - sum(r["split"] == "train" for r in old),
        train_counts=dict(Counter(r["label"] for r in train)),
        **scores,
    )
    report = dict(
        repository="https://github.com/Open-Cascade-SAS/OCCT",
        revision=REV,
        historical_manifest="results/gen5/human/source.json",
        historical_sha256=source.digest(human5.OUT.read_bytes()),
        seed=h.SEED,
        weights_sha256=source.digest(weights.read_bytes()),
        summary=summary,
        rows=[{k: v for k, v in r.items() if k != "text"} for r in old if r["split"] != "train"]
        + [{k: v for k, v in r.items() if k != "text"} for r in new if r["split"] == "train"]
        + [{k: v for k, v in r.items() if k != "text"} | dict(split="occt_test") for r in test],
    )
    if verify:
        require(json.loads(out.read_text()) == report, "Provenance or decisions changed")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path, help="Full CadQuery Git history including release 2.1")
    p.add_argument("--freecad", type=Path, help="Offline FreeCAD 0.19 source tree")
    p.add_argument("--occt", type=Path, help="Offline OCCT 7.5.0 source tree")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--output", type=Path, default=OUT)
    a = p.parse_args()
    run(a.repo, a.freecad, a.occt, a.output, a.weights, a.verify)
