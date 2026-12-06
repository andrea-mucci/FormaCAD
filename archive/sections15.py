"""Compile transformer decisions and reviewed answers into an editable plate."""

import re
from . import affine, fields15 as fields, model15
from .fields15 import eligible as eligible
from .hybrid_native import require


def ranked(scores):
    return sorted(scores, key=scores.get, reverse=True)


def _compile(prompt, answers, net=None, record=None):
    require(isinstance(answers, dict), "Supply named answers.")
    stock, blocks = fields.read(prompt)
    names = [b["heading"] for b in blocks]
    if record is None:
        record = dict(
            counts=model15.counts(net, names),
            operations=[ranked(s) for s in model15.operation_scores(net, names)],
            references={},
        )
    require(
        len(names) == len(record["counts"]) == len(record["operations"]),
        "Missing section decisions.",
    )
    choices = []
    questions = []
    warnings = [
        "Positions are measured from the plate center. Check through cuts and live links before export."
    ]

    def choose(key, options, question, required=True):
        require(options and key not in {c["key"] for c in choices}, "Duplicate choice.")
        choices.append(dict(key=key, options=options, required=required, question=question))
        value = answers.get(key, options[0])
        require(value in options, f"Invalid choice for {key}.")
        if required and key not in answers:
            questions.append(f"{key} — {question} ({', '.join(options)})")
        return value

    features = []
    headings = []
    params = {k: v["mm"] for k, v in stock.items()}
    links = {}
    evidence = dict(stock)
    grouped = set()
    refs = set()
    for block, count, ranking in zip(blocks, record["counts"], record["operations"], strict=True):
        title = block["heading"]
        parts = block["parts"]
        require(
            type(count) is int and count in (1, 2) and count == len(parts),
            "Group prediction disagrees with positions. Give each feature its own heading.",
        )
        require(
            not re.search(r"\b(three|four|five|six|seven|eight|multiple|several)\b", title)
            and (not re.search(r"\b(two|pair|both|2)\b", title) or count == 2),
            "Provide one or two positions per heading.",
        )
        require(len(features) + count <= 8, "Use at most eight features.")
        require(
            len(ranking) == len(fields.FIELDS) and set(ranking) == set(fields.FIELDS),
            "Invalid operation ranking.",
        )
        allowed = fields.family(title)
        if allowed == {"slot_x", "slot_y"}:
            if re.search(r"\b(vertical|y-axis)\b", title):
                allowed = {"slot_y"}
            if re.search(r"\b(horizontal|x-axis)\b", title):
                allowed = {"slot_x"}
        kind = next(k for k in ranking if k in allowed)
        if kind != ranking[0]:
            warnings.append(f"Explicit profile wording restricted {ranking[0]} to {kind}.")
        if kind != ranking[0]:
            choose(
                f"f{len(features) + 1}_kind",
                [kind],
                f"Confirm the {kind} profile. The model suggested {ranking[0]}.",
            )
        first = len(features)
        for j, part in enumerate(parts):
            prefix = f"f{len(features) + 1}_"
            current = dict(part)
            if kind == "rectangle" and "height" in current and "width" not in current:
                choose(
                    prefix + "width_as_height",
                    ["width"],
                    "Does height mean the in-plane Y width of this through opening? Otherwise revise the description.",
                )
                current["width"] = current.pop("height")
            dimensions = fields.FIELDS[kind]
            expected = dimensions | {"x", "y"}
            require(
                set(current) <= expected and {"x", "y"} <= current.keys(),
                f"Check the named fields and both center coordinates for {prefix[:-1]} ({kind}).",
            )
            f = dict(kind=kind, mirror="none", x_from="center", y_from="center")
            for field in sorted(expected):
                key = f[field] = prefix + field
                if field not in current:
                    require(j and field in dimensions, f"Missing {key}.")
                    source = features[first][field]
                    evidence[key] = dict(shared=source)
                    grouped.add(key)
                    # A joint initial measurement does not specify what happens on edit.
                    value = affine.expand_parameters(dict(parameters=params, relations=links))[
                        source
                    ]
                    option = choose(
                        key, ["independent", source], f"Should {key} track {source} when edited?"
                    )
                    if option == "independent":
                        params[key] = value
                    else:
                        links[key] = dict(source=source, scale=1, offset=0)
                    continue
                item = evidence[key] = current[field]
                if "mm" in item:
                    params[key] = item["mm"]
                    continue
                phrase = item["text"]
                candidates, allowed_ids = fields.sources(phrase, field, features)
                if net is not None:
                    record["references"][key] = ranked(
                        model15.reference_scores(net, headings, phrase, candidates)
                    )
                order = record["references"].get(key, [])
                require(sorted(order) == candidates, "Invalid reference ranking.")
                refs.add(key)
                options = [features[i][field] for i in order if i in allowed_ids]
                source = (
                    options[0]
                    if len(options) == 1 and order[0] in allowed_ids
                    else choose(key, options, f"Which earlier dimension controls {key}?")
                )
                links[key] = dict(source=source, scale=1, offset=0)
            features.append(f)
            headings.append(title)
    require(refs == set(record["references"]), "Unexpected reference decision.")
    # Offer equal literals as optional links in either direction, including later
    # features. Never infer a dependency from coincidence. Validate cycles below.
    literals = {k: v for k, v in params.items() if k.startswith("f") and k not in grouped}
    for key, v in literals.items():
        others = [
            k
            for k, w in literals.items()
            if k != key and k.split("_", 1)[1] == key.split("_", 1)[1] and w == v
        ]
        if others:
            source = choose(
                key,
                ["independent", *others],
                f"Keep {key} independent or follow an equal dimension?",
                False,
            )
            if source != "independent":
                del params[key]
                links[key] = dict(source=source, scale=1, offset=0)
    require(answers.keys() <= {c["key"] for c in choices}, "Unknown answer key.")
    q = dict(parameters=params, features=features, edits=[])
    if links:
        q["relations"] = links
    affine.plan(q)
    bindings = [
        dict(parameter=k, field=k, source=evidence[k].get("text", "Shared initial measurement"))
        for k in params
    ]
    trace = dict(
        prompt=prompt, answers=dict(answers), choices=choices, decisions=record, evidence=evidence
    )
    return dict(
        route="sections15",
        source="Section transformer with checked dimensions and references",
        reading=None,
        request=q,
        trace=trace,
        bindings=bindings,
        questions=questions,
        warnings=warnings,
    )


def predict(prompt, weights=None, answers=None):
    return _compile(
        prompt, {} if answers is None else answers, net=model15.load(weights or model15.WEIGHTS)
    )


def replay(a):
    """Rebuild from the prompt and recorded rankings without needing private weights."""
    try:
        t = a["trace"]
        result = _compile(t["prompt"], t["answers"], record=t["decisions"])
        require(
            all(result[k] == a[k] for k in ("trace", "questions", "bindings")),
            "Section evidence or answers changed.",
        )
        return result["request"]
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid Gen-15 review record.") from exc


def revise(a, answers):
    """Apply reviewed choices using the original rankings, including private ones."""
    require(replay(a) == a["request"], "Review differs from its recorded decisions.")
    require(isinstance(answers, dict), "Supply named answers.")
    t = a["trace"]
    return _compile(t["prompt"], t["answers"] | answers, record=t["decisions"])
