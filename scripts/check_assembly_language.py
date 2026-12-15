"""Recount source decisions, review vetoes and current CLI coverage without executing CAD."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from formacad.cli import design as cli
from formacad.data import private_io
from formacad.data.design_schema import Program
from formacad.inspect import design_review
from formacad.models import design_text
from scripts import assembly_benchmark as study, design_benchmark, train_assemblies, train_design


def unpack(row, target):
    draft = Program.from_dict(row["draft"]) if row["draft"] is not None else None
    proposal = design_text.Proposal(draft, row["reason"], row["confidence"])
    if design_benchmark.grade(proposal, target) != row:
        raise ValueError("inconsistent grade")
    return proposal


def recount(root, old, models):
    read = private_io.read_unique
    cases = list(study.panel())
    if study.freeze(cases, models, old) != read(root / "protocol.json"):
        raise ValueError("different protocol")
    if read(root / "snapshot.json") != {
        str(s): train_design.digest(models / f"{s}.pt") for s in train_assemblies.SEEDS
    }:
        raise ValueError("changed model")
    controls = root / "controls.json"
    if train_design.digest(controls) != (root / "controls.sha256").read_text():
        raise ValueError("changed control record")
    vocab = [read(folder / "release.json")["vocab"] for folder in (old, models)]
    evidence = read(root / "evidence.json")
    stats = defaultdict(Counter)
    for c, r, prior in zip(cases, evidence, read(controls), strict=True):
        q = design_text.parse(c.text, limit=design_text.INFERENCE_LIMIT)
        if (r["split"], r["family"], r["issue"], r["tokens"]) != (
            c.split,
            c.family,
            c.issue,
            len(q.tokens),
        ):
            raise ValueError("misaligned case")
        for key in ("network", "review", "eligible"):
            prior[key] = r[key]
        if prior != r:
            raise ValueError("changed controls or geometry")
        for arm in study.ARMS:
            if len(r[arm]) != (1 if arm in design_benchmark.CONTROLS else 3):
                raise ValueError("incomplete decisions")
            for row in r[arm]:
                unpack(row, c.target)
        for extended, raw, review, key in (
            (False, "previous", "previous_review", "prior_unknown"),
            (True, "network", "review", "unknown"),
        ):
            words = vocab[int(extended)]
            if sum(t not in words for t in q.tokens) != r[key]:
                raise ValueError("incorrect unknown count")
            g = stats[c.split]
            if extended:
                g.update(requests=1, tokens=r["tokens"], unknown=r[key])
                g["vocabulary"] = len(words)
            for i, (before, after) in enumerate(zip(r[raw], r[review], strict=True)):
                draft = unpack(before, c.target)
                final = design_review.guard(q, draft, words, extended=extended)
                if design_benchmark.grade(final, c.target) != after:
                    raise ValueError("review disagreement")
                if extended:
                    first = design_review.guard(q, draft, words, extended=True, threshold=0)
                    if r["eligible"][i] != (first.program is not None):
                        raise ValueError("threshold mask disagreement")
                    current = cli.confirm_intent(q, final)
                    if final.program and current.program is None:
                        g["added_vetoes"] += 1
                    g["returned"] += int(current.program is not None)
                    g["exact"] += int(current.program == c.target)
                    g["wrong"] += int(current.program is not None and current.program != c.target)
    summary = study.summarize(cases, evidence)
    summary["vocab"] = list(map(len, vocab))
    if summary != read(root / "summary.json"):
        raise ValueError("summary mismatch")
    return stats, summary


def dimension_tables(summary):
    """Report each supplied field across the four text controls and two raw encoders."""
    cases = summary["complete"]
    arms = cases["arms"]
    methods = (
        ("a · Fixed graph", "constant"),
        ("b · Nearest graph", "nearest"),
        ("c · Aligned retrieval", "transfer"),
        ("d · Rule parser", "parser"),
        ("e · Gen-65 variation", "previous"),
        ("f · Gen-66", "network"),
    )
    fields = sorted(arms["network"]["fields"])
    rates = " / ".join(
        f"{v} at {cases[k] / cases['tokens']:.2%}"
        for v, k in zip(summary["vocab"], ("prior_unknown", "unknown"), strict=True)
    )
    tables = []
    for start in range(0, len(fields), 3):
        names = fields[start : start + 3]
        headers = ["Text method", "Vocabulary at unknown rate"]
        headers.extend(f"{key} · exact, bound, MAE" for key in names)
        rows = [headers, ["---"] + ["---:"] * (len(headers) - 1)]
        for label, key in methods:
            row = [label, rates]
            for name in names:
                counts = arms[key]["fields"][name]
                bound = counts["bound"]
                error = f"{counts['absolute'] / bound:.4g}" if bound else "—"
                row.append(f"{counts['exact']}/{counts['n']}, {bound}, {error}")
            rows.append(row)
        tables.append("\n".join("| " + " | ".join(row) + " |" for row in rows))
    return "\n\n".join(tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dimensions", action="store_true", help="print verified field tables")
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    stats, summary = recount(args.output, args.previous, args.models)
    print(dimension_tables(summary) if args.dimensions else json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
