"""Post-freeze component probes on the same eight challenge layouts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import torch
from . import blind3, blind3_cases, constraints2, formula3, gen3, segment3


def boundaries(segment, row, commands):
    stock, features = blind3_cases.DATA[row["layout"]][:2]
    gold = [list(stock), *[list(f[1:]) for f in features]]
    body = row["prompt"].removesuffix(". " + commands)
    clauses = segment.split(gen3.normalize(body))
    observed = [[float(m) for m in re.findall(gen3.NUM, s)] for s in clauses]
    return dict(ok=observed == gold, clauses=clauses, measurements=observed)


def formulas(model, row, commands):
    target = row["target"]
    p = target["parameters"]
    proposal = dict(
        request=dict(
            features=target["features"],
            parameters=p | blind3_cases.expected(row["layout"], p),
            edits=[],
        ),
        questions=[],
    )
    links = []
    for text in commands.removesuffix(".").split(". "):
        link = model.translate(text)
        constraints2.apply(proposal, link)
        links.append(link)
    return dict(ok=blind3.canonical(proposal["request"]) == blind3.canonical(target), links=links)


def evaluate():
    rows = blind3.inputs()
    segment = segment3.load()
    model = formula3.load()
    probes = {"separate": [], "joined": [], "controlled": [], "conversational": []}
    for row in rows:
        i = row["layout"]
        control, spoken = blind3_cases.DATA[i][4:6]
        work = {
            "control": [
                ("separate", boundaries, segment, control),
                ("controlled", formulas, model, control),
            ],
            "joined": [("joined", boundaries, segment, control)],
            "conversational": [("conversational", formulas, model, spoken)],
        }
        for group, fn, component, text in work.get(row["group"], []):
            try:
                result = fn(component, row, text)
            except ValueError as exc:
                result = dict(ok=False, error=str(exc))
            probes[group].append(dict(layout=i, **result))
    return dict(
        inputs_sha256=blind3.FROZEN,
        weights={
            p.name: sha256(p.read_bytes()).hexdigest() for p in (segment3.WEIGHTS, formula3.WEIGHTS)
        },
        summary={k: sum(r["ok"] for r in v) for k, v in probes.items()},
        probes=probes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["summary"])
