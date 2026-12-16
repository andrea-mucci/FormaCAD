"""Generate or revise a private, review-only parametric design. No scan is required."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

from formacad.data import private_io
from formacad.data.design_schema import Program
from formacad.inspect import design_review, design_consensus, design_binding_review
from formacad.inspect.design_language import confirm_intent as confirm_intent
from formacad.kernel import deadline, design
from formacad.models import design_text


def changes(items):
    result = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or key in result:
            raise ValueError("use one value per input parameter")
        result[key] = float(value)
    return result


def _check_file(path, limit):
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError("invalid input file")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revise(record, updates):
    original = design_review.read_graph(record)
    if record["schema"] == "formacad.design.graph.v1" and {"drain", "saucer"} <= set(original.ops):
        # The validated v1 shape can predate the recess. Allow an explicit
        # increase in floor thickness before applying the v2 minimum.
        revised = Program(original.ops, {**original.values, **updates})
        design.validate(revised)
        return revised
    return design.edit(original, **updates)


def generate(request, checkpoint):
    fingerprint = _check_file(request, 8192)
    sentence = request.read_text(encoding="utf-8")
    if checkpoint.is_dir():
        keys = private_io.read_unique(checkpoint / "review.json")["checkpoints"]
        bindings = set(keys) == set(map(str, design_consensus.BINDING_SEEDS))
        relations = set(keys) == set(map(str, design_consensus.RELATION_SEEDS))
        scope = set(keys) == set(map(str, design_consensus.SCOPE_SEEDS))
        grounding = set(keys) == set(map(str, design_consensus.GROUNDING_SEEDS))
        amendments = set(keys) == set(map(str, design_consensus.AMENDMENT_SEEDS))
        # Gen-73 deliberately reuses Gen-71 seed IDs. load() independently
        # binds the reviewer to the training loss in every checkpoint.
        receipt = checkpoint / "release.json"
        retention = (
            grounding and receipt.is_file() and private_io.read_unique(receipt).get("retention")
        )
        subwords = (
            grounding and receipt.is_file() and private_io.read_unique(receipt).get("subwords")
        )
        if relations or scope or grounding or amendments:
            if retention or subwords:
                from formacad.inspect import design_measurements as reviewer
            elif scope or grounding or amendments:
                from formacad.inspect import design_scope as reviewer
            else:
                from formacad.inspect import design_relations as reviewer

            models, vocab, policy = design_consensus.load(
                checkpoint,
                **(
                    {"subwords": True}
                    if subwords
                    else {"retention": True}
                    if retention
                    else {"amendments": True}
                    if amendments
                    else {"grounding": True}
                    if grounding
                    else dict(relations=relations, scope=scope)
                ),
            )
            schema = (
                design_text.SUBWORD_SCHEMA
                if subwords
                else design_text.GROUNDING_SCHEMA
                if grounding or amendments
                else design_text.RELATION_SCHEMA
            )
        else:
            models, vocab, policy = design_consensus.load(checkpoint, bindings=bindings)
            reviewer = design_binding_review if bindings else design_consensus
            schema = design_text.BINDING_SCHEMA if bindings else design_text.CLAUSE_SCHEMA
        raw = design_text.parse(
            sentence,
            limit=design_text.INFERENCE_LIMIT,
            clauses=True,
            bindings=bindings or relations or scope or grounding or amendments,
        )
        predictions = [design_text.predict(model, vocab, [raw])[0] for model in models]
        final = reviewer.decide(
            raw, predictions, vocab, votes=policy["votes"], threshold=policy["threshold"]
        )
        proposal = final
        weights = policy
    else:
        raw = design_text.parse(sentence, limit=design_text.INFERENCE_LIMIT)
        model, meta = design_text.restore(checkpoint)
        if meta["schema"] in (
            design_text.CLAUSE_SCHEMA,
            design_text.BINDING_SCHEMA,
            design_text.RELATION_SCHEMA,
            design_text.GROUNDING_SCHEMA,
            design_text.SUBWORD_SCHEMA,
        ):
            raise ValueError("use a complete calibrated checkpoint directory")
        vocab = meta["vocab"]
        (proposal,) = design_text.predict(model, vocab, [raw])
        final = design_review.guard(raw, proposal, vocab, extended=model.extended)
        final = confirm_intent(raw, final)
        schema, weights = meta["schema"], _check_file(checkpoint, 32_000_000)
    source = dict(
        request=fingerprint,
        schema=schema,
        weights=weights,
        vocabulary=len(vocab),
        unknown=sum(t not in vocab for t in raw.tokens),
        tokens=len(raw.tokens),
        confidence=proposal.confidence,
    )
    if final.program is None and "shaft" in raw.tokens:
        # Field names are shared across programs. Clarify "height" as insertion
        # only when the user explicitly names both the shaft and its bushings.
        if {"bush", "bushes", "bushing", "bushings"}.intersection(raw.tokens):
            source["shaft_question"] = True
    return final, source


def save(program, source, output):
    """Only plain receipts leave the bounded CAD worker. No user expressions execute."""
    private_io.private_output(output)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        folder = Path(temp)
        checks = deadline.bounded(45, design_review.inspect, program, folder, components=True)
        graph = design.graph(program)
        (folder / "graph.json").write_text(json.dumps(graph, indent=2, allow_nan=False))
        files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.iterdir()}
        receipt = dict(
            approved=False,
            decision="review",
            source=source,
            checks=checks,
            sha256=files,
            notes=graph["notes"],
        )
        (folder / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
        folder.rename(output / "draft")
    return receipt


def clarification(reason, unknown, *, shaft=False):
    if shaft:
        if reason in {"check-height", "check-span"}:
            return (
                "How far does each bushing extend inside the housing, excluding the flange? "
                "Give the housing length separately, in mm or cm."
            )
        labels = {
            "height": "bushing insertion depth inside the housing, excluding the flange",
            "span": "housing length between its end faces",
            "length": "overall shaft length",
            "wall": "radial wall thickness of each bushing",
            "shell": "radial wall thickness of the housing",
            "flange": "axial thickness of each flange",
        }
        kind, _, key = reason.partition("-")
        if kind in {"missing", "repeat"} and key in labels:
            return f"What single value in mm or cm should I use for the {labels[key]}?"
    if reason in {"missing-ribs", "missing-drains"}:
        return f"How many {reason.removeprefix('missing-')} should I use? Give a whole number."
    if reason == "conflicting-instructions":
        return "Can you resolve the conflicting instructions and supply one value per dimension?"
    if reason == "disagreement":
        return "Can you list one dimension per line, with each part name, value and unit?"
    if reason == "check-twist":
        return "Which signed angle should the ribs turn through, viewed from above?"
    if reason in {"check-height", "check-wall", "check-shell", "check-flange", "check-span"}:
        return "Can you label the housing, bushing barrel and flange dimensions separately?"
    if reason in {"check-diameter", "check-bore"}:
        return "Can you label the ring outside and inside diameters separately?"
    if reason == "check-planter":
        return "Can you label the side wall and floor thicknesses separately?"
    if reason == "check-saucer":
        return "Can you give the radial gap on each side between the planter and its saucer?"
    if reason == "check-fit":
        return "Can you state the diametral clearance and tolerance per mating diameter separately?"
    if reason.startswith("missing-") and reason != "missing-unit":
        return f"What value and unit should I use for {reason.removeprefix('missing-')}?"
    if reason.startswith("repeat-"):
        return f"Which single value should I use for {reason.removeprefix('repeat-')}?"
    if reason == "check-axes":
        return "Which length runs along X and which width runs along Y? Label each separately."
    if reason == "unconfirmed-feature":
        return "Can you list the parts and optional features separately with their dimensions?"
    if unknown or reason == "unsupported-feature":
        return "Can you describe the supported features using the terms in the design guide?"
    if reason == "invalid-design":
        return "Can you check the dimensions for collisions, thin walls and fit limits?"
    if reason in {"unaccounted-quantity", "misplaced-unit", "missing-unit"}:
        return "Can you label every length in mm or cm, and any twist in deg?"
    return "Can you give each dimension once with its unit and specify any mating clearances?"


def language(record):
    if "tokens" not in record:
        return {}
    return dict(vocabulary=record["vocabulary"], unknown_rate=record["unknown"] / record["tokens"])


def main(argv=None):
    private_io.disable_crash_dumps()
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--request", type=Path, help="Short UTF-8 request, explicit mm/cm and deg")
    source.add_argument("--graph", type=Path, help="Previous unchanged draft/graph.json")
    parser.add_argument(
        "--set",
        dest="updates",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Edit a source value in mm, degrees or counts. Repeat for linked edits.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Trusted local v1/v2 checkpoint or v3/v4/v5/v6 calibrated directory",
    )
    parser.add_argument("--output", required=True, type=Path, help="Fresh private output directory")
    args = parser.parse_args(argv)
    if args.request and (args.updates or not args.weights):
        parser.error("use --request with --weights only")
    if args.graph and (not args.updates or args.weights):
        parser.error("use --graph with --set only")
    try:
        torch.set_num_threads(1)
        if args.request:
            proposal, record = generate(args.request, args.weights)
            if proposal.program is None:
                print(
                    json.dumps(
                        dict(
                            approved=False,
                            decision="ask",
                            reason=proposal.reason,
                            question=clarification(
                                proposal.reason,
                                record["unknown"],
                                shaft=record.get("shaft_question", False),
                            ),
                            **language(record),
                        )
                    )
                )
                return
            program = proposal.program
        else:
            record = dict(parent=_check_file(args.graph, 32768), changes=changes(args.updates))
            program = revise(private_io.read_unique(args.graph), record["changes"])
        receipt = save(program, record, args.output)
        print(
            json.dumps(
                dict(
                    approved=False,
                    decision=receipt["decision"],
                    notes=receipt["notes"],
                    **language(record),
                )
            )
        )
    except Exception:
        parser.exit(
            2, "Design withheld. Check the input, fit limits, weights and output location.\n"
        )


if __name__ == "__main__":
    main()
