"""Local Gen-73/74 scope diagnostic. No calibration, model selection or review changes."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from formacad.data import private_io
from formacad.eval import design_context, design_controls
from formacad.inspect import design_consensus, design_measurements
from formacad.kernel import design
from formacad.models import design_text
from scripts import check_readability


DIGEST = "625df03495e4712638a9239b35f8dff1ace33d3dd0c92763b00dbd8e4bd54a65"
COMPARISONS = {
    "plain_to_intro": ("plain", "intro"),
    "changed_to_intro": ("changed", "intro_changed"),
    "plain_switch": ("plain", "changed"),
    "intro_switch": ("intro", "intro_changed"),
    "notes_switch": ("notes", "notes_changed"),
    "intro_to_notes": ("intro", "notes"),
    "changed_to_notes": ("intro_changed", "notes_changed"),
    "notes_to_unresolved": ("notes", "unresolved"),
}


def panel():
    rows = design_context.records()
    data = json.dumps(rows, sort_keys=True, default=lambda p: p.to_dict())
    if hashlib.sha256(data.encode()).hexdigest() != DIGEST:
        raise ValueError("changed scope panel")
    streams = {}
    for row in rows:
        target = row["target"]
        if target:
            design.validate(target)
        request = design_text.parse(
            row["text"], clauses=True, bindings=True, limit=design_text.INFERENCE_LIMIT
        )
        if request.numbers != streams.setdefault(row["pair"], request.numbers):
            raise ValueError("changed numeric stream")
        row["request"] = request
    return rows


def check_overlap(rows, examples, requests):
    prompts = {row["text"] for row in rows}
    anchors = {r["target"].values["diameter"] for r in rows if r["target"]}
    if len(anchors) != 64:
        raise ValueError("expected independent anchors")
    for item, request in zip(examples, requests, strict=True):
        if (
            item.text in prompts
            or anchors.intersection(map(float, request.numbers))
            or (item.target and anchors.intersection(item.target.values.values()))
        ):
            raise ValueError("training prompt, literal or target overlaps scope panel")


def preflight(rows):
    # The two releases share all synthetic texts and target drawings.
    from scripts import train_assemblies

    examples, requests, receipt = train_assemblies.release(retention=True)
    check_overlap(rows, examples, requests)
    return dict(count=len(examples), digest=receipt["digest"], overlaps=0)


def _counts(items):
    """Credit fields only on matching operations. Refusals stay in denominators."""
    exact = abstained = correct_refusals = focus_exact = 0
    fields = assigned = correct = 0
    for row, program in items:
        target = row["target"]
        exact += program == target
        abstained += program is None
        if target is None:
            correct_refusals += program is None
            continue
        fields += len(target.values)
        if program is not None and program.ops == target.ops:
            assigned += len(target.values)
            correct += sum(program.values[k] == v for k, v in target.values.items())
            # For negation the matched operation list itself is the test.
            focus_exact += all(
                program.values[k] == target.values[k] for k in design_context.FOCUS[row["axis"]]
            )
    return dict(
        attempts=len(items),
        exact=exact,
        abstained=abstained,
        wrong=len(items) - abstained - exact + correct_refusals,
        correct_refusals=correct_refusals,
        fields=fields,
        assigned=assigned,
        correct_fields=correct,
        focus_exact=focus_exact,
    )


def _paired(left, right):
    """Credit both sides only for the same drawing and replica."""
    both = lost = gained = copied_wrong = 0
    for (a, x), (b, y) in zip(left, right, strict=True):
        if a["pair"] != b["pair"]:
            raise ValueError("unmatched scope contrast")
        ok = x == a["target"]
        changed_ok = y == b["target"]
        both += ok and changed_ok
        lost += ok and not changed_ok
        gained += changed_ok and not ok
        copied_wrong += ok and not changed_ok and x == y and y is not None
    return dict(
        attempts=len(left),
        both=both,
        lost=lost,
        gained=gained,
        neither=len(left) - both - lost - gained,
        copied_wrong=copied_wrong,
    )


def _summary(rows, decisions, vocabulary, pieces):
    arms = {}
    methods = ("parser", "raw", "vote")
    groups = {
        arm: [r for r in rows if r["arm"] == arm] for arm in dict.fromkeys(r["arm"] for r in rows)
    }
    paired = {}
    for arm, group in groups.items():
        tokens = [t for row in group for t in row["request"].tokens]
        arms[arm] = dict(
            cases=len(group),
            tokens=len(tokens),
            unknown=sum(t not in vocabulary for t in tokens),
        )
        if pieces is not None:
            arms[arm]["subwords"] = pieces.coverage([r["request"] for r in group])
    for method in methods:
        items = {
            arm: [(r, p) for r in group for p in decisions[r["pair"], arm][method]]
            for arm, group in groups.items()
        }
        for arm, results in items.items():
            arms[arm][method] = _counts(results)
        paired[method] = {name: _paired(items[a], items[b]) for name, (a, b) in COMPARISONS.items()}
    return dict(vocab=len(vocabulary), arms=arms, paired=paired)


@torch.inference_mode()
def measure(rows, models, vocab, policy):
    if len(models) != 3:
        raise ValueError("expected all three replicas")
    decisions = {}
    for start in range(0, len(rows), 24):
        check_readability.cool()
        chunk = rows[start : start + 24]
        batch = [r["request"] for r in chunk]
        results = [design_text.predict(model, vocab, batch) for model in models]
        for row, trio in zip(chunk, zip(*results, strict=True), strict=True):
            query = row["request"]
            parser = design_controls.parse(query, extended=True)
            voted = design_measurements.decide(query, trio, vocab, **policy)
            decisions[row["pair"], row["arm"]] = dict(
                parser=[parser.program], raw=[p.program for p in trio], vote=[voted.program]
            )
    vocabulary = set(vocab)
    pieces = getattr(models[0], "pieces", None)
    return dict(
        _summary(rows, decisions, vocabulary, pieces),
        policy=policy,
        by_axis={
            axis: _summary([r for r in rows if r["axis"] == axis], decisions, vocabulary, pieces)
            for axis in design_context.FOCUS
        },
    )


def run(rows, previous, models):
    out = {}
    reference = None
    for gen, folder, options in (
        ("73", previous, dict(retention=True)),
        ("74", models, dict(subwords=True)),
    ):
        nets, vocab, locked = design_consensus.load(folder, **options)
        receipt = private_io.read_unique(folder / "release.json")
        key = (receipt["digest"], receipt["count"], receipt["vocab"])
        if key[2] != vocab or (reference is not None and key != reference):
            raise ValueError("expected identical training rows and word vocabulary")
        reference = key
        policy = {k: locked[k] for k in ("votes", "threshold")}
        out[gen] = measure(rows, nets, vocab, policy)
        out[gen]["checkpoints"] = locked["checkpoints"]
    return out


if __name__ == "__main__":
    private_io.disable_crash_dumps()
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", nargs="?", type=Path, help="Gen-73 model folder")
    parser.add_argument("models", nargs="?", type=Path, help="Gen-74 model folder")
    parser.add_argument(
        "--preflight", action="store_true", help="check the shared synthetic release"
    )
    parser.add_argument(
        "--verify", type=Path, help="compare regenerated aggregates with saved JSON"
    )
    args = parser.parse_args()
    if (args.previous is None) != args.preflight or (args.models is None) != args.preflight:
        parser.error("provide both model folders or just --preflight")
    cases = panel()
    report = dict(panel=DIGEST, rows=len(cases), drawings=len({r["pair"] for r in cases}))
    report.update(preflight(cases) if args.preflight else run(cases, args.previous, args.models))
    data = json.dumps(report, sort_keys=True, allow_nan=False)
    if args.verify and data != json.dumps(
        private_io.read_unique(args.verify), sort_keys=True, allow_nan=False
    ):
        raise ValueError("changed scope aggregates")
    print(data)
