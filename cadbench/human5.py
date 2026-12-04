"""Rebuild the Gen-5 question adviser from historical CAD prose, without executing upstream code."""

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re
from urllib.request import urlopen

import torch

from . import human4 as h, human4_source as src
from .hybrid_native import require

WEIGHTS = h.ROOT / "weights/human5.pt"
OUT = h.ROOT / "results/gen5/human/source.json"
FC = "d29fd7d9cb9fb280a1eb47f55e3c73c46d637ba2"
FC_HASH = {
    "Part": "0448e3a3f7d90f2cb3fdae478b67ced6d227f02dc31effde0e53e85f59c0be00",
    "PartDesign": "f8720dc660f8dacdc30fd4ba1e5171c00eea4455655f1e5a4120933998ae18b3",
}
# Distinct command tooltips, excluding the second copy of the same chamfer tooltip.
TOOLTIPS = {
    "Part": {
        "extrusion": [1323],
        "revolve": [1403],
        "fillet": [1431],
        "chamfer": [1459],
        "mirror": [1487],
        "loft": [1584],
        "sweep": [1613],
        "shell": [1838],
    },
    "PartDesign": {
        "extrusion": [1227],
        "hole": [1325],
        "revolve": [1371, 1429],
        "sweep": [1495, 1545, 1694, 1764],
        "loft": [1595, 1645],
        "fillet": [1928],
        "shell": [2042],
        "mirror": [2190],
    },
}
# Curated prose spans inside method docstrings. Check the label against
# the enclosing definition, strip field names and preserve contributor wording.
DOCS = {
    "cadquery/cq.py": {
        "mirror": [1033, 1035, 1038, 1040, 1958, (1962, 1963), 1988, 1995],
        "shell": [1100, 1102, 1104, 1105, (1111, 1112), (1116, 1118), (1127, 1129)],
        "fillet": [1144, (1146, 1147), 1149, 1155],
        "chamfer": [1174, (1176, 1178), (1180, 1182), 1185, 1192, 1196],
        "hole": [2500, 2502, 2506, 2508, 2512, (2514, 2515), 2521, 2555, 2559, 2561, 2607],
        "extrusion": [(2651, 2652), 2662, 2663, 2711, 2717, 2718, 2721, 3121],
        "revolve": [2756, 2758, 2759, 2760, 2762],
        "sweep": [2825, 2827, 2828, 3212, 3216, 3217],
        "loft": [3102],
    },
    "cadquery/occ_impl/shapes.py": {
        "mirror": [(509, 510), (512, 513), 514],
        "fillet": [1919, 1920],
        "chamfer": [1937, 1938, 1939],
        "shell": [1976, 1979],
        "loft": [2277],
        "extrusion": [2365, 2380, 2381, 2421, (2431, 2432)],
        "revolve": [2468, 2486],
        "sweep": [2551, 2555, 2606],
    },
}
METHODS = {
    **src.CALLS,
    "extrusion": "extrude twistExtrude _extrude extrudeLinear extrudeLinearWithRotation",
    "sweep": "sweep _sweep sweep_multi",
    "loft": "loft makeLoft",
}
# A simple lexical baseline and a stress test that removes the same words.
STEMS = {
    "hole": "hole|cborehole|cskhole",
    "extrusion": "extru",
    "mirror": "mirror",
    "fillet": "fillet",
    "chamfer": "chamfer",
    "shell": "shell",
    "loft": "loft",
    "revolve": "revol",
    "sweep": "sweep|swept",
}
NAMES = re.compile(r"\b(?:" + "|".join(f"(?P<{k}>{v})" for k, v in STEMS.items()) + r")\w*", re.I)


def docs(repo):
    for path, groups in DOCS.items():
        data = src.git(repo, "show", src.REV + ":" + path)
        lines = data.decode().splitlines()
        owners = src.blame(repo, path)
        require(len(lines) == len(owners), "Missing line attribution")
        defs = [
            n
            for n in ast.walk(ast.parse(data))
            if isinstance(n, ast.FunctionDef) and ast.get_docstring(n)
        ]
        for label, spans in groups.items():
            for span in spans:
                a, b = span if isinstance(span, tuple) else (span, span)
                matches = [
                    f
                    for f in defs
                    if f.body[0].lineno <= a <= b <= f.body[0].end_lineno
                    and f.name in METHODS[label].split()
                ]
                require(len(matches) == 1, f"Incorrect method for {path}:{a}")
                method = matches[0]
                text = " ".join(" ".join(lines[a - 1 : b]).split())
                text = (
                    re.sub(r"^:(?:param|type) [^:]+: ", "", text)
                    .replace("*", "")
                    .replace("`", "")
                    .removesuffix("::")
                )
                yield dict(
                    text=text,
                    split="train",
                    path=path,
                    lines=[a, b],
                    label=label,
                    authors=[
                        dict(commit=c, author=name) for c, name in sorted(set(owners[a - 1 : b]))
                    ],
                    file_sha256=src.digest(data),
                    text_sha256=src.digest(text.encode()),
                    definition=method.name,
                    definition_line=method.lineno,
                )


def freecad(folder):
    for mod, groups in TOOLTIPS.items():
        path = f"src/Mod/{mod}/Gui/Command.cpp"
        if folder is None:
            url = f"https://raw.githubusercontent.com/FreeCAD/FreeCAD/{FC}/{path}"
            with urlopen(url, timeout=30) as response:
                data = response.read()
        else:
            data = (folder / path).read_bytes()
        require(src.digest(data) == FC_HASH[mod], f"Use unmodified FreeCAD 0.19 bytes for {path}")
        lines = data.decode().splitlines()
        for label, numbers in groups.items():
            for n in numbers:
                m = re.fullmatch(r'\s*sToolTipText\s*=\s*QT_TR_NOOP\("([^"]+)"\);', lines[n - 1])
                require(m is not None, f"Expected tooltip at {path}:{n}")
                text = m[1]
                yield dict(
                    text=text,
                    split="external",
                    path=path,
                    lines=[n, n],
                    label=label,
                    file_sha256=src.digest(data),
                    text_sha256=src.digest(text.encode()),
                )


def validate(rows):
    reserved = json.loads((Path(__file__).with_name("transfer2_sources.json")).read_text())
    seen = set()
    paths = {}
    for r in rows:
        path = r["path"]
        require(
            r["split"] in {"train", "test", "external"} and r["label"] in h.LABELS,
            "Unknown split or class",
        )
        require(
            Path(path).name not in reserved and r["file_sha256"] not in reserved.values(),
            "Reserved transfer design",
        )
        require(paths.setdefault(r["file_sha256"], r["split"]) == r["split"], "Shared source file")
        key = tuple(re.findall("[a-z0-9]+", r["text"].lower()))
        require(key and key not in seen, f"Duplicate or empty wording at {path}:{r['lines']}")
        seen.add(key)
        require(r["text_sha256"] == src.digest(r["text"].encode()), "Changed text")
        if r["split"] == "train":
            require(
                r["authors"] and path in {*DOCS, "tests/test_cadquery.py"},
                "Unattributed or non-training source",
            )


def evaluate(rows, models):
    result = {}
    for split in ("test", "external"):
        cases = [r for r in rows if r["split"] == split]
        for r in cases:
            name = NAMES.search(r["text"])
            r["keyword"] = name.lastgroup if name else None
        scores = dict(
            total=len(cases),
            keyword_correct=sum(r["keyword"] == r["label"] for r in cases),
            keyword_offered=sum(r["keyword"] is not None for r in cases),
        )
        for version, model in models.items():
            for r in cases:
                p = model.predict(r["text"])
                masked = model.predict(NAMES.sub(" ", r["text"]))
                r[version] = dict(predicted=p["label"], offered=p["offer"], masked=masked["label"])
            scores[version] = dict(
                correct=sum(r[version]["predicted"] == r["label"] for r in cases),
                offered=sum(r[version]["offered"] for r in cases),
                offered_correct=sum(
                    r[version]["offered"] and r[version]["predicted"] == r["label"] for r in cases
                ),
                masked_correct=sum(r[version]["masked"] == r["label"] for r in cases),
            )
        result[split] = scores
    return result


def records(repo, folder=None):
    require(
        src.git(repo, "rev-parse", "--is-shallow-repository").strip() == b"false",
        "Need full history for attribution",
    )
    old = src.records(repo)
    frozen = json.loads((h.OUT / "source.json").read_text())["rows"]
    require(
        [{k: v for k, v in r.items() if k != "text"} for r in old]
        == [{k: v for k, v in r.items() if k not in ("predicted", "offered")} for r in frozen],
        "Gen-4 split changed",
    )
    rows = old + list(docs(repo)) + list(freecad(folder))
    validate(rows)
    return rows


def run(repo, folder, out, weights, verify, local_train=None):
    torch.set_num_threads(1)
    rows = records(repo, folder)
    train = [r for r in rows if r["split"] == "train"]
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
    model = h.Adviser(torch.load(weights, map_location="cpu", weights_only=True))
    summary = dict(
        train=len(train),
        train_counts=dict(Counter(r["label"] for r in train)),
        **evaluate(rows, dict(gen4=h.load(), gen5=model)),
    )
    report = dict(
        cadquery=src.REPO,
        revision=src.REV,
        external="https://github.com/FreeCAD/FreeCAD",
        external_revision=FC,
        weights_sha256=src.digest(weights.read_bytes()),
        seed=h.SEED,
        summary=summary,
        rows=[{k: v for k, v in r.items() if k != "text"} for r in rows],
    )
    if verify:
        require(json.loads(out.read_text()) == report, "Provenance or predictions changed")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
    if local_train:
        with local_train.open("x", encoding="utf-8") as stream:
            for row in train:
                stream.write(json.dumps(row) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument(
        "--freecad",
        type=Path,
        help="Offline FreeCAD 0.19 checkout. Otherwise fetch two hash-checked source files.",
    )
    p.add_argument("--verify", action="store_true")
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument(
        "--local-train",
        type=Path,
        help="Also reconstruct normalized training excerpts in a new local JSONL file. See HUMAN5.md for notices.",
    )
    a = p.parse_args()
    run(a.repo, a.freecad, a.output, a.weights, a.verify, a.local_train)
