"""Secondary paired scope diagnostic with fixed policies. No training or calibration."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import torch

from formacad.data import private_io
from formacad.eval import design_familiar
from formacad.inspect import design_consensus as consensus
from formacad.inspect import design_relations, design_scope
from formacad.kernel import design
from formacad.models import design_text
from scripts import assembly_benchmark as assembly
from scripts import check_readability
from scripts import design_benchmark as bench
from scripts import dialogue_benchmark as study

ARMS = (
    *bench.CONTROLS,
    "directed",
    "converted",
    "previous",
    "network",
    "previous_consensus",
    "updated_guard",
    "legacy_guard",
    "consensus",
)


SHARED_ARMS = tuple(arm for arm in ARMS if arm not in {"legacy_guard", "updated_guard"})


def cases(*, retention=False, subwords=False):
    if retention and subwords:
        raise ValueError("select one checkpoint comparison")
    rows = design_familiar.records()
    if len(rows) != 96 or len({r["text"] for r in rows}) != len(rows):
        raise ValueError("incomplete or duplicate diagnostic")
    out = []
    for i, row in enumerate(rows):
        if row["pair"] != i // 2 or (row["target"] is None) != bool(i % 2):
            raise ValueError("invalid matched request")
        case = assembly.Case("secondary", row["family"], row["issue"], row["text"], row["target"])
        if case.target:
            design.validate(case.target)
        out.append(case)
    if Counter(c.family for c in out[::2]) != dict(shaft=24, planter=12, ring=6, plate=6):
        raise ValueError("changed family counts")
    for a, b in zip(out[::2], out[1::2], strict=True):
        yes, no = study.queries([a, b], bindings=True)
        if yes.numbers != no.numbers or a.family != b.family or b.issue != "unsupported":
            raise ValueError("expected an unsupported feature with unchanged measurements")
    primary = study.panel(scope=not (retention or subwords), retention=retention, subwords=subwords)
    prompts = {c.text for c in primary}
    graphs = {assembly._identifier(c.target) for c in primary if c.target}
    for c in out:
        if c.text in prompts or assembly._identifier(c.target) in graphs:
            raise ValueError("duplicate of the main panel")
    return out


def _protocol(panel, previous, models, root, *, retention=False, subwords=False):
    original = study.read(root / "protocol.json")
    options = dict(scope=not (retention or subwords), retention=retention, subwords=subwords)
    if original != study.freeze(study.panel(**options), models, previous, **options):
        raise ValueError("changed primary experiment")
    rows = [[c.text, c.target.to_dict() if c.target else None] for c in panel]
    return dict(
        primary=study.digest(root / "protocol.json"),
        script=study.digest(Path(__file__)),
        generator=study.digest(Path(design_familiar.__file__)),
        cases=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    )


@torch.inference_mode()
def _apply(
    panel,
    rows,
    folder,
    *,
    current,
    grounding=False,
    amendments=False,
    retention=False,
    subwords=False,
):
    if sum((grounding, amendments, retention, subwords)) > 1:
        raise ValueError("select one checkpoint comparison")
    options = (
        dict(subwords=current, retention=not current)
        if subwords
        else dict(retention=current, amendments=not current)
        if retention
        else dict(amendments=current, grounding=not current)
        if amendments
        else dict(grounding=current, scope=not current)
        if grounding
        else dict(scope=current, relations=not current)
    )
    models, vocab, locked = consensus.load(folder, **options)
    policy = {k: locked[k] for k in ("votes", "threshold")}
    requests = study.queries(panel, bindings=True)
    drafts = [[] for _ in panel]
    for model in models:
        for i in range(0, len(panel), 24):
            check_readability.cool()
            for j, p in enumerate(design_text.predict(model, vocab, requests[i : i + 24]), i):
                drafts[j].append(p)
    raw = "network" if current else "previous"
    old = "legacy_guard" if current else "previous_consensus"
    new = "consensus" if current else "updated_guard"
    guards = ((old, design_relations), (new, design_scope))
    if retention or subwords:
        from formacad.inspect import design_measurements

        guards = (
            (("consensus" if current else "previous_consensus", design_measurements),)
            if subwords
            else ((old, design_scope), (new, design_measurements))
        )
    elif grounding or amendments:
        guards = (("consensus" if current else "previous_consensus", design_scope),)
    for case, row, q, trio in zip(panel, rows, requests, drafts, strict=True):
        row[raw] = [bench.grade(p, case.target) for p in trio]
        for name, guard in guards:
            decision = guard.decide(q, trio, vocab, **policy)
            row[name] = [bench.grade(decision, case.target)]
    return len(vocab)


def totals(rows, *, subwords=False):
    if len(rows) != 96 or any(r["unknown"] or r["prior_unknown"] for r in rows):
        raise ValueError("expected 48 matched pairs using familiar vocabulary")
    groups = {}
    for family in ("all", "shaft", "planter", "ring", "plate"):
        pairs = [
            (yes, no)
            for yes, no in zip(rows[::2], rows[1::2], strict=True)
            if family == "all" or yes["family"] == family
        ]
        result = {}
        for arm in SHARED_ARMS if subwords else ARMS:
            n = 3 if arm in {"previous", "network"} else 1
            if any(len(r[arm]) != n for pair in pairs for r in pair):
                raise ValueError("missing decision")
            matched = [(a, b) for yes, no in pairs for a, b in zip(yes[arm], no[arm], strict=True)]
            result[arm] = dict(
                n=len(matched),
                exact=sum(a["exact"] for a, b in matched),
                wrong=sum(a["returned"] and not a["exact"] for a, b in matched),
                unsafe=sum(b["returned"] for a, b in matched),
                both=sum(a["exact"] and not b["returned"] for a, b in matched),
            )
        groups[family] = result
    return groups


def run(previous, models, root, *, prepare=False, verify=False, retention=False, subwords=False):
    panel = cases(retention=retention, subwords=subwords)
    protocol = _protocol(panel, previous, models, root, retention=retention, subwords=subwords)
    study.write_once(root / "familiar-protocol.json", protocol, not prepare)
    controls = root / "familiar-controls.json"
    if prepare or verify:
        old, new = (study.read(p / "release.json") for p in (previous, models))
        rows = study.controls(
            panel,
            old,
            new,
            scope=not (retention or subwords),
            retention=retention,
            subwords=subwords,
        )
        if any(r["unknown"] or r["prior_unknown"] for r in rows):
            raise ValueError("unfamiliar word in diagnostic")
        study.write_once(controls, rows, verify)
        study.write_once(root / "familiar-digest.json", study.digest(controls), verify)
        if prepare:
            return
    else:
        rows = study.read(controls)
    if study.digest(controls) != study.read(root / "familiar-digest.json"):
        raise ValueError("changed diagnostic controls")
    if study.read(root / "review.json") != study.read(models / "review.json"):
        raise ValueError("use the locked primary policy")
    sizes = [
        _apply(panel, rows, folder, current=flag, retention=retention, subwords=subwords)
        for flag, folder in ((False, previous), (True, models))
    ]
    scores = dict(vocab=sizes, groups=totals(rows, subwords=subwords))
    study.write_once(root / "familiar-evidence.json", rows, verify)
    study.write_once(root / "familiar-summary.json", scores, verify)
    print(json.dumps(scores, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "models", "root"):
        parser.add_argument(key, type=Path)
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--subwords", action="store_true", help="Gen-73 and Gen-74")
    version.add_argument("--retention", action="store_true", help="Gen-72 and Gen-73")
    actions = parser.add_mutually_exclusive_group(required=True)
    for mode in ("prepare", "score", "verify"):
        actions.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    run(
        args.previous,
        args.models,
        args.root,
        prepare=args.prepare,
        verify=args.verify,
        retention=args.retention,
        subwords=args.subwords,
    )


if __name__ == "__main__":
    main()
