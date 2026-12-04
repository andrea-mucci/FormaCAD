"""Reconstruct historical human technical prose from pinned Git objects without executing CAD files."""

import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import torch
from . import human4 as h
from .hybrid_native import require

REPO = "https://github.com/CadQuery/cadquery"
REV = "184a985066284c3895dc58499c0b6bcafaaaa15f"
# Curated source line spans and intended operation labels. Confirm corresponding API calls statically.
TRAIN = {
    "loft": [362],
    "revolve": [400, 409, 417, 435, 453, 511],
    "sweep": [753, 873, 879, 891, 938],
    "hole": [1209, 1290, 1403, 1839, 1854, 1873],
    "extrusion": [(1243, 1244), 1465, 2697, 2703, 2714, 2735, 2746, (3250, 3252)],
    "mirror": [1681, 1695, 1755],
    "fillet": [1793, 2605],
    "chamfer": [1809, 1817, 1831],
    "shell": [1657, 1947],
}
TEST = {
    4: {"extrusion": [9, (20, 21)]},
    5: {"extrusion": [7, 36]},
    7: {"extrusion": [25]},
    9: {"mirror": [(19, 20), (31, 32)], "extrusion": [33]},
    10: {"extrusion": [23]},
    11: {"mirror": [16]},
    15: {"hole": [14, 15]},
    17: {"shell": [3, 10]},
    18: {"loft": [3, 13]},
    19: {"hole": [3, (9, 11), (12, 13)]},
    20: {"fillet": [3, 9]},
    21: {"hole": [(10, 11)]},
    22: {"revolve": [9]},
    23: {"sweep": [9, 16]},
}
CALLS = dict(
    hole="hole cutBlind cutThruAll cboreHole cskHole",
    extrusion="extrude",
    mirror="mirror mirrorX mirrorY",
    fillet="fillet",
    chamfer="chamfer",
    shell="shell",
    loft="loft",
    revolve="revolve",
    sweep="sweep",
)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def digest(data):
    return sha256(data).hexdigest()


def blame(repo, path):
    owners = []
    for line in git(repo, "blame", "--line-porcelain", REV, "--", path).decode().splitlines():
        if re.match(r"^[0-9a-f]{40} \d+ \d+", line):
            commit = line.split()[0]
        if line.startswith("author "):
            author = line[7:]
        if line.startswith("\t"):
            owners.append((commit, author))
    return owners


def records(repo):
    paths = git(repo, "ls-tree", "-r", "--name-only", REV, "examples").decode().splitlines()
    specs = [
        ("train", "tests/test_cadquery.py", TRAIN),
        ("test", "tests/test_workplanes.py", {"mirror": [157, 209, 238]}),
    ]
    for i, labels in TEST.items():
        (path,) = [p for p in paths if p.startswith(f"examples/Ex{i:03}_") and p.endswith(".py")]
        specs.append(("test", path, labels))
    seen = set()
    rows = []
    for split, path, labels in specs:
        data = git(repo, "show", REV + ":" + path)
        tree = ast.parse(data)
        lines = data.decode().splitlines()
        owners = blame(repo, path)
        require(len(lines) == len(owners), "Missing attribution")
        for label, spans in labels.items():
            for span in spans:
                a, b = span if isinstance(span, tuple) else (span, span)
                text = " ".join(
                    re.sub(r"^#\s*(?:\d+[a-z]?\.\s+)?", "", s.strip().strip('"'))
                    for s in lines[a - 1 : b]
                )
                key = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
                require(key and key not in seen, f"Empty or duplicate phrase {path}:{a}")
                seen.add(key)
                enclosing = [
                    f
                    for f in ast.walk(tree)
                    if isinstance(f, ast.FunctionDef) and f.lineno <= a <= f.end_lineno
                ]
                scope = enclosing[0] if enclosing else tree
                calls = [
                    (n.end_lineno, n.func.attr)
                    for n in ast.walk(scope)
                    if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr in CALLS[label].split()
                    and n.end_lineno >= a
                ]
                require(calls, f"No call for {path}:{a} {label} {text}")
                line, method = min(calls)
                authors = [
                    dict(commit=c, author=name) for c, name in sorted(set(owners[a - 1 : b]))
                ]
                rows.append(
                    dict(
                        text=text,
                        split=split,
                        path=path,
                        lines=[a, b],
                        authors=authors,
                        file_sha256=digest(data),
                        text_sha256=digest(text.encode()),
                        label=label,
                        call=method,
                        call_line=line,
                    )
                )
    return rows


def run(repo, out, weights, verify):
    torch.set_num_threads(1)
    require(
        git(repo, "rev-parse", "--is-shallow-repository").strip() == b"false",
        "Use full history for attribution",
    )
    license_bytes = git(repo, "show", REV + ":LICENSE")
    require(
        license_bytes == (h.OUT / "CadQuery-LICENSE.txt").read_bytes(), "Changed source license"
    )
    rows = records(repo)
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    require(not {r["path"] for r in train} & {r["path"] for r in test}, "Overlapping source files")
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
    model = h.load(weights)
    summary = dict(
        train=len(train),
        test=len(test),
        correct=0,
        offered=0,
        offered_correct=0,
        majority_correct=0,
    )
    majority = Counter(r["label"] for r in train).most_common(1)[0][0]
    for r in rows:
        text = r.pop("text")
        if r["split"] == "test":
            p = model.predict(text)
            r.update(predicted=p["label"], offered=p["offer"])
            ok = p["label"] == r["label"]
            summary["correct"] += ok
            summary["offered"] += p["offer"]
            summary["offered_correct"] += ok and p["offer"]
            summary["majority_correct"] += majority == r["label"]
    report = dict(
        repository=REPO,
        revision=REV,
        license_sha256=digest(license_bytes),
        weights_sha256=digest(weights.read_bytes()),
        seed=h.SEED,
        summary=summary,
        rows=rows,
    )
    if verify:
        require(json.loads(out.read_text()) == report, "Provenance or held-out decisions changed")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--output", type=Path, default=h.OUT / "source.json")
    p.add_argument("--weights", type=Path, default=h.WEIGHTS)
    a = p.parse_args()
    run(a.repo, a.output, a.weights, a.verify)
