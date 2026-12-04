"""Probe wording beyond the selector vocabulary and changes that preserve design intent."""

import argparse
import json
from pathlib import Path
from collections import Counter
from .context_links import cases
from . import context_language as language

PARAPHRASES = dict(
    tallest="boss that rises the highest",
    shortest="boss with the least height",
    widest="boss with the largest outside diameter",
    narrowest="boss with the smallest outside diameter",
    leftmost="boss furthest to the left",
    rightmost="boss furthest to the right",
    earliest="boss that was added before the other one",
    latest="boss added most recently",
)


def variants(case):
    text = case["prompt"]
    name = case["id"].split("-")[0]
    plate, rest = text.split(". ", 1)
    body, links = rest.split(" Link ", 1)
    yield "original", text
    yield "stock_last", body + " " + plate + ". Link " + links
    yield "mixed_units", text.replace("48 mm", "4.8 cm").replace(" 6 mm", " 0.6 cm")
    yield "paraphrase", text.replace(name + " boss", PARAPHRASES[name])


def independent(parser):
    phrases = json.loads(
        (
            Path(__file__).resolve().parents[1] / "results/context/independent-phrases.json"
        ).read_text()
    )
    rows = []
    for case in cases():
        key = case["id"].split("-")[0]
        for phrase in phrases[key]:
            prompt = case["prompt"].replace("the " + key + " boss", phrase)
            row = dict(id=case["id"], phrase=phrase, prompt=prompt)
            for mode in ("frozen", "normalized"):
                try:
                    a = (
                        parser.inspect(prompt)
                        if mode == "frozen"
                        else language.inspect(parser, prompt)
                    )
                    row[mode] = (
                        "exact" if a["request"] == case["target"] | dict(edits=[]) else "different"
                    )
                except ValueError:
                    row[mode] = "rejected"
            rows.append(row)
    return dict(
        counts={m: dict(Counter(r[m] for r in rows)) for m in ("frozen", "normalized")}, rows=rows
    )


def run(parser):
    rows = []
    for case in cases():
        for kind, prompt in variants(case):
            expected = case["target"] | dict(edits=[])
            try:
                a = parser.inspect(prompt)
                outcome = "exact" if a["request"] == expected else "different"
                detail = dict(prediction=a["request"], questions=a["questions"])
            except ValueError as exc:
                outcome = "rejected"
                detail = dict(error=str(exc))
            rows.append(dict(id=case["id"], variant=kind, prompt=prompt, outcome=outcome, **detail))
    return dict(
        counts={
            k: dict(Counter(r["outcome"] for r in rows if r["variant"] == k))
            for k in sorted({r["variant"] for r in rows})
        },
        rows=rows,
    )


if __name__ == "__main__":
    from . import context

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    parser = context.load()
    results = run(parser)
    results["independent"] = independent(parser)
    print(results["independent"]["counts"])
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(results["counts"])
