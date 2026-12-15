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
from formacad.inspect import design_review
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


def confirm_intent(request, proposal):
    """Last CLI veto before export, including contradictions in otherwise known terms."""
    program = proposal.program
    if not program:
        return proposal
    words = request.tokens
    shaft_terms = {
        "bushing",
        "bushings",
        "bush",
        "bushes",
        "spacer",
        "flange",
        "flanges",
        "flanged",
        "shaft",
    }
    if "shaft" not in program.ops and shaft_terms.intersection(words):
        return design_text.Proposal(None, "unconfirmed-feature")
    for i, word in enumerate(words):
        if word == "without":
            # "Bushing length without flange" defines barrel length. A separate
            # exclusion anywhere else still needs confirmation.
            if not (
                "shaft" in program.ops
                and i >= 2
                and words[i - 2 : i + 2] == ("bushing", "length", "without", "flange")
            ):
                return design_text.Proposal(None, "unconfirmed-feature")
    if "tolerance" in program.values:
        # A multiset of lengths alone cannot attest the declared tolerance.
        stops = {",", ";", ".", "and", "|", "/", design_text.SPECIAL[2]}
        candidates = {"tolerance": set(), "clearance": set()}
        for index, pos in enumerate(request.positions):
            if pos + 1 >= len(words) or words[pos + 1] not in design_text.LENGTH_UNITS:
                continue
            labels = set()
            for start, step in ((pos - 1, -1), (pos + 2, 1)):
                for offset in range(7):
                    k = start + step * offset
                    if not 0 <= k < len(words) or words[k] in stops:
                        break
                    if words[k] in {"tolerance", "tol", "±"}:
                        labels.add("tolerance")
                    if words[k] in {"clearance", "gap", "play"}:
                        labels.add("clearance")
            for key in labels:
                candidates[key].add(design_text.copy_number(request, index, key))
        # Lists separated by a newline appear adjacent after tokenization.
        # A nearby label may therefore be for the *next* quantity.
        if any(values and program.values[key] not in values for key, values in candidates.items()):
            return design_text.Proposal(None, "check-fit")
    return proposal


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
    raw = design_text.parse(request.read_text(encoding="utf-8"), limit=design_text.INFERENCE_LIMIT)
    model, meta = design_text.restore(checkpoint)
    (proposal,) = design_text.predict(model, meta["vocab"], [raw])
    final = design_review.guard(raw, proposal, meta["vocab"], extended=model.extended)
    final = confirm_intent(raw, final)
    source = dict(
        request=fingerprint,
        schema=meta["schema"],
        weights=_check_file(checkpoint, 32_000_000),
        vocabulary=len(meta["vocab"]),
        unknown=sum(t not in meta["vocab"] for t in raw.tokens),
        tokens=len(raw.tokens),
        confidence=proposal.confidence,
    )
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


def clarification(reason, unknown):
    if reason in {"missing-ribs", "missing-drains"}:
        return f"How many {reason.removeprefix('missing-')} should I use? Give a whole number."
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
    parser.add_argument("--weights", type=Path, help="Trusted local text checkpoint")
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
                            question=clarification(proposal.reason, record["unknown"]),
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
