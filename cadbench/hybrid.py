"""Predict a bounded CAD recipe, apply explicit dimension changes and export editable solids."""

import argparse
import json
from pathlib import Path
import re

from .hybrid_data import normalize, measurement
from .hybrid_geometry import compile_graph, oracle
from .fixtures import write_json

ROOT = Path(__file__).resolve().parents[1]


def patch(command, values):
    match = re.fullmatch(r"set\s+@([0-8])\s+to\s+(.+)", command.strip(), re.I)
    if not match or int(match[1]) >= len(values):
        raise ValueError("use Set @N to VALUE UNIT with an existing slot")
    value = measurement(match[2])
    if value == values[int(match[1])]:
        raise ValueError("edit leaves the dimension unchanged")
    return {"p" + match[1]: value}


def describe(tokens, values):
    from .hybrid_geometry import ARITY

    labels = {
        "plate": ("width", "depth", "thickness"),
        "disk": ("diameter", "thickness"),
        "bore": ("diameter",),
        "square": ("side",),
        "pocket": ("diameter", "depth"),
        "boss": ("diameter", "height"),
        "xholes": ("diameter",),
        "yholes": ("diameter",),
        "xposts": ("diameter", "height"),
        "yposts": ("diameter", "height"),
        "corners": ("diameter",),
        "studs": ("diameter", "height"),
    }
    i = 0
    result = []
    while i < len(tokens):
        op = tokens[i]
        n = ARITY[op]
        args = tokens[i + 1 : i + 1 + n]
        result.append(
            op
            + "  "
            + ", ".join(
                f"{name} {ref} = {values[int(ref[1:])]} mm"
                for name, ref in zip(labels[op], args, strict=True)
            )
        )
        i += 1 + n
    return result


def predict(checkpoint, prompt):
    import torch
    from .hybrid_model import load

    text, values = normalize(prompt)
    torch.set_num_threads(1)
    model = load(checkpoint)
    tokens = model.predict(text, constrained=True)
    compile_graph(tokens, values)
    unknown = sorted({w for w in text.split() if not w.startswith("@") and w not in model.vocab})
    return dict(
        prompt=prompt,
        text=text,
        values=values,
        tokens=tokens,
        operations=describe(tokens, values),
        unfamiliar_words=unknown,
    )


def export_request(request, commands, out):
    from .design import build, compare_shapes
    from .hybrid_native import export

    tokens, values = request["tokens"], request["values"]
    graph = compile_graph(tokens, values)
    edits = [patch(c, values) for c in commands]
    for edit in [{}, *edits]:
        updated = [edit.get(f"p{i}", v) for i, v in enumerate(values)]
        expected = oracle(tokens, updated)
        actual, _ = build(graph, edit or None)
        if not compare_shapes(expected, actual)["ok"]:
            raise ValueError("independent construction mismatch")
    report = export(graph, out, edits)
    if not report["ok"]:
        raise ValueError(report.get("error", "native comparison failed"))
    write_json(
        out / "recipe.json",
        dict(**request, edits=edits, geometry_verified=True, intent_verified=False),
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt", nargs="?")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "weights/hybrid.pt")
    p.add_argument("--recipe", type=Path, help="reuse a saved recipe without predicting again")
    p.add_argument(
        "--edit",
        action="append",
        default=[],
        help="independent change, for example 'Set @0 to 85 mm'",
    )
    p.add_argument(
        "--output",
        type=Path,
        help="fresh export directory. Omit to inspect the interpretation only",
    )
    a = p.parse_args()
    if bool(a.prompt) == bool(a.recipe):
        p.error("supply either a prompt or a saved recipe")
    if a.edit and not a.output:
        p.error("edits require an export directory")
    try:
        if a.recipe:
            saved = json.loads(a.recipe.read_text())
            tokens, values = saved["tokens"], saved["values"]
            compile_graph(tokens, values)
            request = dict(
                tokens=tokens,
                values=values,
                operations=describe(tokens, values),
                source="explicit recipe",
            )
        else:
            request = predict(a.checkpoint, a.prompt)
        print(*request["operations"], sep="\n")
        if request.get("unfamiliar_words"):
            print("Unfamiliar words may be ignored — " + ", ".join(request["unfamiliar_words"]))
        print(
            "Check the interpretation. Geometry checks cannot establish that the request was understood."
        )
        if a.output:
            report = export_request(request, a.edit, a.output)
            print(f"Verified {len(report['checks'])} state(s). Open {a.output / 'part.FCStd'}")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
