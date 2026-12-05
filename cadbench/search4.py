"""Bounded segmentation search, executable solid checks and clarification labels."""

from collections import defaultdict
from copy import deepcopy
import json
import re
import torch
from . import segment3, gen2
from .design import build, metrics
from .hybrid_native import require
from .unified_geometry import compile_graph


@torch.inference_mode()
def partitions(model, text, limit=4):
    """Keep several high-scoring boundary paths, including alternate cuts in one gap."""
    ts = list(segment3.tokens(text))
    require(ts and len(text) <= 6000, "Supply a short dimensioned part.")
    x = torch.tensor([[model.vocab.get(t, 1) for t, _ in ts]])
    scores = model.model(x)[0].tolist()
    gaps = defaultdict(list)
    n = 0
    for (token, pos), score in zip(ts, scores, strict=True):
        if n >= 3 and (token.isalpha() or token in segment3.MEASURES or token == "("):
            gaps[n].append((score, pos))
        n += int(token in segment3.MEASURES)
    require(6 <= n <= 102, "Specify a plate and fully dimensioned features.")
    gaps[n] = [(0, None)]
    best = {(0, 0): [(0, ())]}
    for end, choices in sorted(gaps.items()):
        cuts = sorted(choices, reverse=True)[:limit]
        for count in range(1, 18):
            if end == n and count == 1:
                continue
            paths = [
                (v + s, path + ((pos,) if pos is not None else ()))
                for j in range(end - 6, end - 2)
                for v, path in best.get((j, count - 1), [])
                for s, pos in cuts
            ]
            if paths:
                best[end, count] = sorted(paths, reverse=True)[:limit]
    ranked = sorted(
        (p for (end, _), paths in best.items() if end == n for p in paths), reverse=True
    )
    seen = set()
    for score, starts in ranked:
        try:
            parts = segment3.partition(text, starts)
        except ValueError:
            continue
        key = tuple(parts)
        if key in seen:
            continue
        seen.add(key)
        yield parts
        if len(seen) >= limit:
            return


# One explicit alternative per turn. Preserve the complete surrounding description.
ALTERNATIVES = re.compile(
    r"\b(?:either\s+)?(horizontal|vertical|left|right|top|bottom|first|second|third|fourth|x|y|fillet|chamfer)(\s+(?:edge|side|axis|boss|slot))?\s+or\s+(?:the\s+)?(horizontal|vertical|left|right|top|bottom|first|second|third|fourth|x|y|fillet|chamfer)\b",
    re.I,
)


def readings(prompt):
    # “Either side of” expresses reflection, not an unresolved disjunction.
    prompt = re.sub(r"\beither side of\b", "each side of", prompt, flags=re.I)
    prompt = re.sub(
        r"\s+whenever either (?:moves|changes)(?=\s*(?:[.;]|$))", "", prompt, flags=re.I
    )
    matches = list(ALTERNATIVES.finditer(prompt))
    if not matches:
        return [(None, prompt)]
    require(len(matches) == 1, "Which alternative should be used first? Give one choice at a time.")
    m = matches[0]
    a, noun, b = m.groups()
    suffix = prompt[m.end() :]
    if noun and not suffix.lower().lstrip().startswith(noun.strip().lower()):
        suffix = noun + suffix
    return [(v, prompt[: m.start()] + v + suffix) for v in (a, b)]


def key(a):
    return json.dumps(gen2.signature(a), sort_keys=True)


def solid(request):
    graph = compile_graph(request)
    return metrics(build(graph)[0])


def probe(request):
    """Try a small independent stock edit. A tight valid design may fail this optional probe."""
    p = request["parameters"]
    name = "width"
    value = p[name] * (1.01 if p[name] < 990 else 0.99)
    edit = {name: value}
    try:
        graph = compile_graph(request | dict(edits=[edit]))
        result = metrics(build(graph, edit)[0])
        return dict(ok=True, edit=edit, volume_mm3=result["volume_mm3"])
    except Exception as exc:
        return dict(ok=False, edit=edit, error=str(exc))


def describe(a):
    r = a["request"]
    p = r["parameters"]
    fields = {"feature count": str(len(r["features"]))}
    for i, f in enumerate(r["features"], 1):
        for k in (
            "kind",
            "parent",
            "mirror",
            "x_from",
            "y_from",
            "x",
            "y",
            "diameter",
            "length",
            "width",
            "height",
            "recess",
            "angle",
            "tilt",
        ):
            if k not in f:
                continue
            v = f[k]
            label = {
                "kind": "operation",
                "x_from": "X reference",
                "y_from": "Y reference",
                "mirror": "reflection",
            }.get(k, k)
            fields[f"feature {i} {label}"] = {
                "slot_x": "horizontal slot",
                "slot_y": "vertical slot",
            }.get(v, str(p.get(v, v)).replace("_", " "))
    if r.get("finish"):
        fields["edge treatment"] = r["finish"]["kind"] + " " + r["finish"]["edges"]
    if a.get("reading"):
        fields["wording"] = a["reading"]
    for k, v in p.items():
        fields["dimension " + k] = f"{v:g}"
    for k, v in r.get("relations", {}).items():
        fields["formula for " + k] = json.dumps(v, sort_keys=True)
    for i, b in enumerate(a["bindings"], 1):
        fields[f"measurement {i}"] = b["parameter"]
    return fields


def clarify(options):
    if len(options) < 2:
        return None
    rows = [describe(a) for a in options]
    keys = list(dict.fromkeys(k for row in rows for k in row))
    chosen = []
    for k in keys:
        if len({row.get(k) for row in rows}) < 2:
            continue
        chosen.append(k)
        if len({tuple(row.get(v) for v in chosen) for row in rows}) == len(rows):
            break
    question = (
        f"Which {chosen[0]} did you intend?"
        if chosen
        else "Which editable interpretation did you intend?"
    )
    labels = [
        ", ".join(k + " = " + row.get(k, "absent") for k in chosen) or a["source"]
        for row, a in zip(rows, options, strict=True)
    ]
    return dict(
        question=question,
        options=[dict(id=a["id"], label=label) for a, label in zip(options, labels, strict=True)],
        required=True,
    )


def select(proposals, attempted, rejected, prompt):
    unique = {}
    for a in proposals:
        fingerprint = key(a)
        if fingerprint in unique:
            unique[fingerprint]["support"].append(a["source"])
        else:
            unique[fingerprint] = a | dict(support=[a["source"]])
    survivors = []
    invalid = 0
    for rank, a in enumerate(unique.values()):
        try:
            geometry = solid(a["request"])
        except Exception as exc:
            invalid += 1
            rejected.append(dict(source=a["source"], stage="solid", error=str(exc)))
            continue
        if len(unique) > 1:
            geometry["probe"] = probe(a["request"])
        survivors.append(a | dict(geometry=geometry, initial_rank=rank + 1))
    require(
        survivors, "No valid solid. " + " ".join(dict.fromkeys(e["error"] for e in rejected))[:700]
    )

    def failed(a):
        return not a["geometry"].get("probe", {}).get("ok", True)

    survivors.sort(key=failed)
    for i, a in enumerate(survivors, 1):
        a.update(id=i, prompt=prompt, mode="gen4", review_required=True)
        if failed(a):
            a["warnings"].append(
                "The trial width edit failed. Inspect the geometry report before changing the plate."
            )
    selected = deepcopy(survivors[0])
    if len({a.get("reading") for a in proposals}) == 1 and selected.get("reading"):
        selected["questions"].append(
            "Only one interpretation survived. Is " + selected["reading"] + " what you intended?"
        )
    question = clarify(survivors)
    if question:
        selected["questions"].insert(0, question["question"])
    return selected | dict(
        candidates=survivors,
        clarification=question,
        selection=dict(
            attempted=attempted,
            distinct=len(unique),
            invalid=invalid,
            edit_failures=sum(map(failed, survivors)),
            geometry_changed=selected["initial_rank"] != 1,
            selected=1,
            source=selected["source"],
            rejected=rejected,
        ),
    )


def answer(proposal, choice):
    require(
        type(choice) is int
        and proposal.get("mode")
        in (
            "gen4",
            "gen5",
            "gen6",
            "gen6-whole",
            "gen7",
            "gen7-whole",
            "gen8",
            "gen8-whole",
            "gen9",
            "gen9-whole",
            "gen10",
            "gen10-whole",
            "gen11",
            "gen11-whole",
            "gen12",
            "gen12-whole",
            "gen13",
            "gen13-whole",
            "gen14",
            "gen14-whole",
            "gen15",
        ),
        "Choose a numbered interpretation from a supported proposal.",
    )
    options = [a for a in proposal["candidates"] if a["id"] == choice]
    require(len(options) == 1, "Choose one of the listed interpretations.")
    a = deepcopy(options[0])
    solid(a["request"])
    if proposal.get("policy"):
        a["policy"] = deepcopy(proposal["policy"])
        if choice == proposal["selection"]["selected"] and not proposal.get("clarification"):
            a["questions"] = list(proposal["questions"])
    return a | dict(
        clarification=None,
        answered=choice,
        selection=proposal["selection"] | dict(selected=choice, source=a["source"]),
    )
