"""Post-study wording diagnostic. Supply all nine field labels from each target."""

import argparse
import json
from pathlib import Path

import torch

from formacad.data import private_io
from formacad.eval import design_controls, design_references
from scripts import assembly_benchmark, check_familiar, design_benchmark, dialogue_benchmark


LABELS = {
    "barrel": "barrel length",
    "inserted": "length of each bush inside the housing",
    "ambiguous": "bushing length",
}


def forms(source=design_references):
    """Only the insertion label changes across versions of a drawing."""
    for r in source.records():
        p = r["target"]
        if not p or r["family"] != "shaft":
            continue
        spacer = " Add a matching sleeve spacer between the bushings." if "spacer" in p.ops else ""
        for key, label in LABELS.items():
            text = (
                "Make a centered shaft in a round housing with two opposed flanged bushings, "
                "flanges out.{spacer}\nShaft diameter {diameter:.12g} mm\nshaft length {length:.12g} mm\n"
                "bushing wall {wall:g} mm\n{label} {height:g} mm\nflange thickness {flange:g} mm\n"
                "diametral clearance at both fits {clearance:g} mm\n"
                "tolerance per mating diameter +/-{tolerance:g} mm\n"
                "housing length {span:g} mm\nhousing wall {shell:g} mm."
            ).format(label=label, spacer=spacer, **p.values)
            target = None if key == "ambiguous" else p
            yield assembly_benchmark.Case("supplied", "shaft", key, text, target)


def run(previous, models, *, grounding=False, amendments=False, retention=False, subwords=False):
    if sum((grounding, amendments, retention, subwords)) > 1:
        raise ValueError("select one shaft panel")
    if subwords:
        from formacad.eval import design_subwords

        panel = list(forms(design_subwords))
    elif retention:
        from formacad.eval import design_retention

        panel = list(forms(design_retention))
    elif amendments:
        from formacad.eval import design_revisions

        panel = list(forms(design_revisions))
    elif grounding:
        from formacad.eval import design_attribution

        panel = list(forms(design_attribution))
    else:
        panel = list(forms())
    requests = dialogue_benchmark.queries(panel, bindings=True)
    rows = [
        {"parser": [design_benchmark.grade(design_controls.parse(q, extended=True), case.target)]}
        for q, case in zip(requests, panel, strict=True)
    ]
    outputs = {}
    for flag, folder in ((False, previous), (True, models)):
        size = check_familiar._apply(
            panel,
            rows,
            folder,
            current=flag,
            grounding=grounding,
            amendments=amendments,
            retention=retention,
            subwords=subwords,
        )
        vocab = private_io.read_unique(folder / "release.json")["vocab"]
        if len(vocab) != size:
            raise ValueError("unexpected vocabulary size")
        names = ("network", "consensus") if flag else ("previous", "previous_consensus")
        for key in LABELS:
            ids = [i for i, case in enumerate(panel) if case.issue == key]
            if len(ids) != 96:
                raise ValueError("missing shaft form")
            out = outputs.setdefault(key, {})
            for name in (*names, "parser"):
                grades = [grade for i in ids for grade in rows[i][name]]
                out[name] = dict(
                    attempts=len(grades),
                    correct=sum(g["exact"] for g in grades),
                    wrong_drafts=sum(g["returned"] and not g["exact"] for g in grades),
                )
            tokens = [t for i in ids for t in requests[i].tokens]
            out[str(size)] = dict(tokens=len(tokens), unknown=sum(t not in vocab for t in tokens))
    return outputs


if __name__ == "__main__":
    private_io.disable_crash_dumps()
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--subwords", action="store_true", help="Gen-73 and Gen-74")
    version.add_argument("--retention", action="store_true", help="Gen-72 and Gen-73")
    version.add_argument("--amendments", action="store_true", help="Gen-71 and Gen-72")
    version.add_argument(
        "--grounding", action="store_true", help="Gen-70 and Gen-71 on the new shaft drawings"
    )
    parser.add_argument("previous", type=Path)
    parser.add_argument("models", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.previous,
                args.models,
                grounding=args.grounding,
                amendments=args.amendments,
                retention=args.retention,
                subwords=args.subwords,
            )
        )
    )
