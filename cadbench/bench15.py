"""Local paired-card benchmark. Keep the entire output private, including model traces.

Only the submitted text goes to the first-pass parsers. The separately labelled
simulation uses the card key to answer offered questions. It cannot add operations,
invent options, replace the proposal, or select a better candidate by geometry.
"""

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

from . import affine, design, human14_intake as intake, unified_geometry as cad
from .hybrid_native import require


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def trials(request, edits=None):
    """Probe independent handles one at a time unless supplied a fixed edit suite."""
    p = request["parameters"]
    if edits is None:
        edits = [{k: value + 0.5} for k, value in sorted(p.items())]
    require(isinstance(edits, list) and edits, "Supply a nonempty edit suite.")
    require(len(set(map(encode, edits))) == len(edits), "Duplicate edit.")
    for edit in edits:
        affine.plan(request, edit)
        require(any(p[k] != v for k, v in edit.items()), "Each edit must change a value.")
    return edits


def centers(request):
    """Card scope is distinct, unmirrored feature centers in the plate frame."""
    p = affine.expand_parameters(request)

    def value(key):
        if key == 0:
            return 0
        return -p[key[1:]] if key.startswith("-") else p[key]

    result = {}
    for f in request["features"]:
        require(
            f["mirror"] == "none" and f["x_from"] == f["y_from"] == "center" and "parent" not in f,
            "Unsupported card coordinate frame.",
        )
        point = (value(f["x"]), value(f["y"]))
        require(point not in result, "Ambiguous feature center.")
        result[point] = f
    return result


def alignment(target, proposal):
    """Freeze handle correspondence at nominal centers, never rematch after edits."""
    left, right = centers(target), centers(proposal)
    require(left.keys() == right.keys(), "Different sets of feature centers.")
    mapping = {k: k for k in ("width", "depth", "thickness")}
    for point, f in left.items():
        other = right[point]
        for field in ("x", "y", *cad.GEOMETRY_SIZES[f["kind"]]):
            if field in other:
                mapping[f[field]] = other[field]
    return mapping


def matched_links(target, proposal):
    """Compare directed, single-source affine edges after nominal correspondence."""
    try:
        names = alignment(target, proposal)
    except ValueError:
        return 0
    correct = set()
    for key, link in target.get("relations", {}).items():
        source = names.get(link.get("source"))
        name = names.get(key)
        if name and source and proposal.get("relations", {}).get(name) == link | {"source": source}:
            correct.add(name)
    return len(correct)


def translate(edit, mapping, request):
    """Preserve edit direction. A derived field cannot act as an independent handle."""
    result = {}
    for name, value in edit.items():
        key = mapping.get(name)
        require(isinstance(key, str), "Missing editable dimension.")
        if key.startswith("-"):
            key, value = key[1:], -value
        require(key in request["parameters"], "Expected an independent handle.")
        require(key not in result or result[key] == value, "Conflicting shared edits.")
        result[key] = value
    return result


def replies(target, proposal):
    """A reference-assisted experiment, limited to the offered choices."""
    choices = proposal["trace"].get("choices", [])
    if not choices:
        return {}
    mapping = alignment(target, proposal["request"])
    expected = {v: "independent" for k, v in mapping.items() if k in target["parameters"]}
    for key, link in target.get("relations", {}).items():
        if link.get("scale") == 1 and link.get("offset") == 0 and key in mapping:
            expected[mapping[key]] = mapping.get(link["source"])
    answers = {}
    for choice in choices:
        key = choice["key"]
        value = expected.get(key)
        if key.endswith("_width_as_height") and key.removesuffix("_as_height") in mapping.values():
            value = "width"
        if value is not None and value in choice["options"]:
            answers[key] = value
    return answers


@lru_cache(maxsize=48)
def reference(target, edit):
    # An invalid reference is a benchmark error, never a failed prediction.
    return cad.oracle(json.loads(target), json.loads(edit))


@lru_cache(maxsize=2048)
def compare(target, candidate, change):
    """Build the proposed graph and compare against the independent workplane oracle."""
    edit = json.loads(change)
    original = reference(target, change)
    q = json.loads(candidate)
    try:
        translated = translate(edit, alignment(json.loads(target), q), q) if edit else {}
        shape = design.build(cad.compile_graph(q), translated or None)[0]
        match = design.compare_shapes(original, shape)
        return dict(
            ok=match["ok"],
            status=match["status"],
            relative_difference=match.get("relative_difference"),
            applied=translated,
        )
    except Exception as error:
        # Invalid proposals, missing handles and kernel exceptions stay in the denominator.
        return dict(ok=False, status="failed", error=str(error))


def predict(reader, text):
    try:
        return reader.inspect(text)
    except ValueError as error:
        return dict(abstention=str(error))


def score(target, edits, proposal):
    """Score top previews even if clarification blocks their use. Report both counts."""
    q = proposal.get("request")
    choices = proposal.get("trace", {}).get("choices", [])
    answered = proposal.get("trace", {}).get("answers", {})
    open_choices = [c for c in choices if c["key"] not in answered]
    required = sum(bool(c["required"]) for c in open_choices)
    pending = bool(required or proposal.get("pending") or proposal.get("clarification"))
    row = dict(
        proposed=q is not None,
        pending=pending,
        required_questions=required,
        optional_questions=len(open_choices) - required,
        reference_links=len(target.get("relations", {})),
        proposed_links=len(q.get("relations", {})) if q else 0,
        matched_links=matched_links(target, q) if q else 0,
        starting_shape=False,
        ready_shape=False,
        matched_edits=0,
        edit_trials=len(edits),
        all_trials=False,
        ready_all_trials=False,
    )
    if q is None:
        return row
    target, candidate = encode(target), encode(q)
    nominal = compare(target, candidate, encode({}))
    attempts = [compare(target, candidate, encode(edit)) for edit in edits]
    matching = sum(bool(a["ok"]) for a in attempts)
    complete = bool(nominal["ok"] and matching == len(edits))
    return row | dict(
        nominal=nominal,
        edits=attempts,
        starting_shape=bool(nominal["ok"]),
        ready_shape=bool(nominal["ok"] and not pending),
        matched_edits=matching,
        all_trials=complete,
        ready_all_trials=complete and not pending,
    )


def summarize(rows):
    keys = (
        "proposed",
        "pending",
        "required_questions",
        "optional_questions",
        "reference_links",
        "proposed_links",
        "matched_links",
        "starting_shape",
        "ready_shape",
        "matched_edits",
        "edit_trials",
        "all_trials",
        "ready_all_trials",
    )
    return dict(
        descriptions=len(rows),
        abstentions=sum(not r["proposed"] for r in rows),
        **{key: sum(r[key] for r in rows) for key in keys},
    )


def simulate(target, proposal, answer):
    try:
        values = replies(target, proposal) if proposal.get("request") else {}
        return dict(answers=values, proposal=answer(proposal, values) if values else proposal)
    except ValueError as error:
        return dict(simulation_error=str(error), proposal=dict(abstention=str(error)))


def evaluate(cases, readers, answer):
    # Freeze every first pass before using the reference for any simulation.
    predictions = [
        {name: predict(reader, case["text"]) for name, reader in readers.items()} for case in cases
    ]
    rows = []
    for case, predicted in zip(cases, predictions, strict=True):
        q, edits = case["request"], case["edits"]
        for edit in [{}, *edits]:
            reference(encode(q), encode(edit))
        scores = {k: score(q, edits, a) for k, a in predicted.items()}
        rows.append(
            dict(
                layout=case["layout"],
                mode=case["mode"],
                edits=edits,
                proposals=predicted,
                scores=scores,
            )
        )
    for case, row in zip(cases, rows, strict=True):
        result = simulate(case["request"], row["proposals"]["gen15"], answer)
        row["reference_assisted"] = result
        row["scores"]["reference_assisted"] = score(
            case["request"], case["edits"], result["proposal"]
        )
    return dict(
        summary={
            k: summarize([r["scores"][k] for r in rows]) for k in (*readers, "reference_assisted")
        },
        rows=rows,
    )


def cases(paths, edits=None):
    result, pairs, writers = [], set(), set()
    split = None
    for path in paths:
        record = intake.read(path)
        if split is None:
            split = record["split"]
        require(split in ("train", "test"), "Unknown split.")
        rows = intake.submission(record, split)
        pair = (rows[0]["writer"], rows[0]["layout"])
        require(pair not in pairs, "Repeated writer and layout.")
        pairs.add(pair)
        writers.add(pair[0])
        suite = trials(rows[0]["request"], None if edits is None else edits.get(pair[1], []))
        result.extend(r | dict(edits=suite) for r in rows)
    require(result, "Supply paired submissions.")
    if edits is not None:
        require(set(edits) == {layout for _, layout in pairs}, "Edit suite and layouts differ.")
    return result, dict(split=split, writers=len(writers), pairs=len(pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh local private JSON file")
    parser.add_argument(
        "--edits", type=Path, help="Optional JSON object mapping layouts to edit lists"
    )
    parser.add_argument("--weights", type=Path, help="Optional Gen-15 checkpoint, e.g. a local fit")
    args = parser.parse_args()
    from . import gen14, gen15, model15

    require(not args.output.exists(), "Choose a fresh private output path.")
    suite = json.loads(args.edits.read_text()) if args.edits else None
    inputs, metadata = cases(args.cards, suite)
    readers = dict(gen14=gen14.load(), gen15=gen15.load(section_weights=args.weights))
    report = evaluate(
        inputs, readers, lambda a, values: gen15.answer(a, values, weights=args.weights)
    )
    report.update(
        **metadata,
        custom_weights=args.weights is not None,
        section_weights_sha256=hashlib.sha256(
            (args.weights or model15.WEIGHTS).read_bytes()
        ).hexdigest(),
        protocol="fixed edits" if suite else "each independent parameter +0.5 mm separately",
        notice="Private. Paired descriptions are correlated. Reference-assisted scores use the answer key.",
    )
    with open(
        args.output, "x", encoding="utf8", opener=lambda path, flags: os.open(path, flags, 0o600)
    ) as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
