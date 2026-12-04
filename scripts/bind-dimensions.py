"""Post-hoc diagnostic. Learn exact wording and dimension slots from fitting examples only."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.tiny_cad import score, sha, load, generate  # noqa: E402
from cadbench.fixtures import write_json  # noqa: E402

NUMBER = r"[0-9]+(?:\.[0-9]+)?"
ASSIGN = re.compile(r"^([A-Za-z_]\w*) = (" + NUMBER + r")$", re.M)
MARK = "\nStarting program:\n"


def learn(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["task"] == "design":
            groups[row["family"]].append(row)
    rules = []
    for family, examples in groups.items():
        fields = [re.split("(" + NUMBER + ")", r["prompt"]) for r in examples]
        keys = set(examples[0]["parameters"])
        found = set()
        pattern = ""
        for column in zip(*fields, strict=True):
            if len(set(column)) == 1:
                pattern += re.escape(column[0])
                continue
            names = [
                k
                for k in keys
                if all(str(r["parameters"][k]) == v for r, v in zip(examples, column, strict=True))
            ]
            if len(names) != 1:
                raise ValueError("ambiguous varying dimension")
            key = names[0]
            pattern += f"(?P={key})" if key in found else f"(?P<{key}>{NUMBER})"
            found.add(key)
        if found != keys:
            raise ValueError("incomplete dimension coverage")
        rules.append((family, re.compile(pattern), examples[0]["completion"]))
    return rules


def bind(prompt, rules):
    description, sep, tail = prompt.partition(MARK)
    matches = [
        (m.groupdict(), code) for _, pattern, code in rules if (m := pattern.fullmatch(description))
    ]
    if len(matches) != 1:
        return None
    values, template = matches[0]
    if sep:
        change = re.fullmatch(
            r"(.+)\nSet ([A-Za-z_]\w*) to ("
            + NUMBER
            + r") mm and preserve the remaining relationships\.",
            tail,
            re.S,
        )
        if not change:
            return None
        source, key, value = change.groups()
        if key not in values or replace(template, values) != source:
            return None
        values[key] = value
    return values, template


def replace(code, values):
    names = [m[1] for m in ASSIGN.finditer(code)]
    if sorted(names) != sorted(values):
        return None
    return ASSIGN.sub(lambda m: m[1] + " = " + values[m[1]], code)


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results/phase1-pilot")
    p.add_argument("--prompt")
    p.add_argument("--checkpoint", type=Path)
    a = p.parse_args()
    root = a.results
    report = json.loads((root / "model.json").read_text())
    pairs = root / "synthetic-pairs.jsonl"
    if sha(pairs.read_bytes()) != report["pairs_sha256"]:
        raise ValueError("changed data")
    data = {r["id"]: r for r in read(pairs)}
    ids = json.loads((root / "local-review.json").read_text())["local_fit_ids"]
    rules = learn([data[i] for i in ids])
    if a.prompt is not None:
        bound = bind(a.prompt, rules)
        if not bound:
            raise SystemExit("No unambiguous training wording matched.")
        values, code = bound
        if a.checkpoint:
            import torch

            torch.set_num_threads(1)
            model, codec, _ = load(a.checkpoint)
            code, ended = generate(model, codec, a.prompt)
            if not ended:
                raise SystemExit("Incomplete prediction")
        result = replace(code, values)
        if result is None:
            raise SystemExit("Dimension declarations differ")
        print(json.dumps(dict(unverified_program=result), indent=2))
        return
    groups = defaultdict(
        lambda: dict(total=0, recognized=0, rebound=0, geometry=0, exact=0, template_exact=0)
    )
    rows = []
    for r in read(root / "last-predictions.jsonl"):
        example = data[r["id"]]
        bound = bind(example["prompt"], rules)
        summary = groups[r["split"] + "_" + r["task"]]
        summary["total"] += 1
        if not bound:
            continue
        values, template = bound
        summary["recognized"] += 1
        candidate = replace(r["prediction"], values) if r["ended"] else None
        baseline = replace(template, values)
        expected = example["completion"]
        summary["template_exact"] += int(baseline == expected)
        check = (
            score(candidate, expected, True)
            if candidate is not None
            else dict(geometry=False, exact=False, error="missing or ambiguous declarations")
        )
        summary["rebound"] += int(candidate is not None)
        for k in ("geometry", "exact"):
            summary[k] += int(check[k])
        rows.append(dict(id=r["id"], values=values, template_exact=baseline == expected, **check))
    write_json(
        root / "binding.json",
        dict(
            scope="Exploratory analysis after inspecting failures. Match exact fitting wording, bind numeric slots to final-epoch declarations, preserve the predicted operations. Template baseline uses the first fitting program of the matched family. Unrecognized prompts count as failures.",
            groups=dict(groups),
            recognized_rows=rows,
        ),
    )
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    main()
