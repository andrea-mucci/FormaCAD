"""Recover a restricted native construction chain and complete missing Boolean choices."""

import argparse
import json
import math
import tempfile
from pathlib import Path

import cadquery as cq
import torch
from torch import nn

from . import native18
from .organic16_mesh import check

KINDS = {"Part::Box": "box", "Part::Cylinder": "cylinder"}
OPS = {"Part::Cut": "cut", "Part::Fuse": "fuse"}
FIELDS = {"box": ["Length", "Width", "Height"], "cylinder": ["Radius", "Height"]}
AXES = ["Placement.Base." + x for x in "xyz"]


def extract(path):
    g = native18.extract(path)
    objects = g["objects"]
    check(
        objects.get("Dimensions", {}).get("type") == "App::VarSet",
        "expected Dimensions variable set",
    )
    params = {k: float(v) for k, v in g["cached"].items() if k.startswith("Dimensions.Param_")}
    check(
        params and not any(k.startswith("Dimensions.") for k in g["formulas"]),
        "expected literal parameters",
    )
    tools = [k for k, v in objects.items() if v["type"] in KINDS]
    ops = [k for k, v in objects.items() if v["type"] in OPS]
    check(
        1 <= len(ops) <= 32
        and len(tools) == len(ops) + 1
        and len(objects) == len(tools) + len(ops) + 1,
        "unsupported object set",
    )
    links = {}
    for e in g["links"]:
        pair = (e["owner"], e["property"])
        check(e["resolved"] and pair not in links, "ambiguous or external reference")
        links[pair] = e["target"]
    check(len(links) == 2 * len(ops), "unsupported links")
    roots = set(ops) - set(links.values())
    check(len(roots) == 1, "expected one result")
    cursor = roots.pop()
    chain = []
    while cursor in ops:
        check(len(chain) < len(ops), "cyclic history")
        tool = links.get((cursor, "Tool"))
        check(tool in tools, "expected primitive tool")
        chain.append((tool, OPS[objects[cursor]["type"]]))
        cursor = links.get((cursor, "Base"))
    chain.reverse()
    order = [cursor] + [x for x, _ in chain]
    check(len(chain) == len(ops) and set(order) == set(tools), "disconnected or reused tools")
    for name in tools + ops:
        props = objects[name]["properties"]
        placement = props.get("Placement", {})
        check(
            all(abs(float(placement.get("Q" + str(i), "nan"))) < 1e-9 for i in range(3))
            and abs(abs(float(placement.get("Q3", "nan"))) - 1) < 1e-9,
            "rotated placement or invalid quaternion",
        )
        if name in ops:
            check(
                all(abs(float(placement.get("P" + x, "nan"))) < 1e-9 for x in "xyz")
                and not objects[name]["expressions"],
                "transformed Boolean",
            )
        if objects[name]["type"] == "Part::Cylinder":
            check(float(props.get("Angle", {}).get("value", "nan")) == 360, "partial cylinder")
    primitives = []
    for name in order:
        obj = objects[name]
        kind = KINDS[obj["type"]]
        fields = AXES + FIELDS[kind]
        check(
            set(obj["expressions"]) == set(fields), "expected fully bound dimensions and placements"
        )
        primitives.append(dict(kind=kind, expressions=obj["expressions"]))
    recipe = dict(parameters=params, primitives=primitives)
    # Validate the saved nominal state before accepting edits or masking labels.
    for name, (kind, *computed) in zip(order, dimensions(recipe), strict=True):
        props = objects[name]["properties"]
        values = [props["Placement"].get("P" + axis, "nan") for axis in "xyz"]
        values.extend(props.get(field, {}).get("value", "nan") for field in FIELDS[kind])
        check(
            all(
                math.isclose(float(saved), value, rel_tol=1e-9, abs_tol=1e-7)
                for saved, value in zip(values, computed, strict=True)
            ),
            "missing or stale primitive placement or dimension",
        )
    return recipe, [op for _, op in chain]


def dimensions(recipe, edits=None):
    params = dict(recipe["parameters"])
    check(set(edits or {}) <= params.keys(), "unknown parameter")
    params.update(edits or {})
    check(
        all(
            type(v) in (int, float) and math.isfinite(v) and abs(v) <= 1e5 for v in params.values()
        ),
        "invalid parameters",
    )

    def lookup(k):
        check(k in params, "unknown expression reference")
        return params[k], 0

    result = []
    check(2 <= len(recipe["primitives"]) <= 33, "unsupported chain length")
    for item in recipe["primitives"]:
        kind = item["kind"]
        check(kind in FIELDS, "unknown primitive")
        fields = AXES + FIELDS[kind]
        check(set(item["expressions"]) == set(fields), "wrong dimensions")
        numbers = []
        for key in fields:
            v, u = native18.arithmetic(item["expressions"][key], lookup)
            check(
                u == 1 and abs(v) <= 1e5 and (key in AXES or v > 1e-5),
                "invalid primitive measurement",
            )
            numbers.append(v)
        result.append((kind, *numbers))
    return result


def features(rows):
    height = rows[0][-1]
    scale = max(rows[0][4:])
    tokens = []
    for kind, x, y, z, *size in rows:
        a, b, h = size if kind == "box" else (2 * size[0], 2 * size[0], size[1])
        tokens.append(
            [
                float(kind == "box"),
                x / scale,
                y / scale,
                z / height,
                a / scale,
                b / scale,
                h / height,
                (z + h) / height,
            ]
        )
    return torch.tensor(tokens, dtype=torch.float32)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(8, 32)
        self.position = nn.Embedding(33, 32)
        layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(32, 2)

    def forward(self, tokens, padding):
        x = self.project(tokens) + self.position(
            torch.arange(tokens.shape[1], device=tokens.device)
        )
        return self.head(self.encoder(x, src_key_padding_mask=padding))[:, 1:]


@torch.inference_mode()
def predict(model, rows):
    x = features(rows)[None]
    logits = model(x, torch.zeros(x.shape[:2], dtype=torch.bool))[0]
    return [("cut", "fuse")[i] for i in logits.argmax(-1).tolist()]


def primitive(row):
    kind, x, y, z, *size = row
    start = cq.Vector(x, y, z)
    return cq.Solid.makeBox(*size, start) if kind == "box" else cq.Solid.makeCylinder(*size, start)


def apply(base, tool, op):
    check(op in OPS.values(), "unknown operation")
    part = base.cut(tool) if op == "cut" else base.fuse(tool)
    check(len(part.Solids()) == 1 and part.isValid(), "invalid or disconnected result")
    delta = part.Volume() - base.Volume()
    check((delta if op == "fuse" else -delta) > 1e-7, "operation did not change volume")
    return part


def replay(rows, choices, repair=False):
    check(len(rows) == len(choices) + 1, "operation count mismatch")
    part = primitive(rows[0])
    used = []
    for row, choice in zip(rows[1:], choices, strict=True):
        tool = primitive(row)
        check(choice in OPS.values(), "unknown operation")
        try:
            part = apply(part, tool, choice)
        except ValueError:
            if not repair:
                raise
            choice = "cut" if choice == "fuse" else "fuse"
            part = apply(part, tool, choice)
        used.append(choice)
    return part, used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--weights", type=Path, help="Hide stored choices and infer them with a local checkpoint"
    )
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    recipe, stored = extract(a.file)
    edits = {}
    for arg in a.set:
        k, v = arg.split("=", 1)
        check(k not in edits, "duplicate parameter")
        edits[k] = float(v)
    nominal = dimensions(recipe)
    rows = dimensions(recipe, edits)
    choices = stored
    if a.weights:
        model = Predictor()
        checkpoint = torch.load(a.weights, map_location="cpu", weights_only=True)
        check(checkpoint.get("schema") == "formacad.history19.v1", "unsupported checkpoint")
        model.load_state_dict(checkpoint["model"])
        choices = predict(model.eval(), nominal)
    check(not a.repair or a.weights, "repair is for inferred operations only")
    part, used = replay(nominal, choices, a.repair)
    if edits:
        # Preserve the nominal history during edits, as in held-out verification.
        part, _ = replay(rows, used)
    check(not a.output.exists(), "choose a fresh output directory")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        recipe=recipe,
        edits=edits,
        inferred=bool(a.weights),
        proposed=choices,
        used=used,
        review_required=True,
        volume_mm3=part.Volume(),
    )
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir(mode=0o700)
        path = stage / "part.step"
        part.exportStep(str(path))
        reopened = cq.importers.importStep(str(path)).val()
        check(
            reopened.isValid()
            and len(reopened.Solids()) == 1
            and math.isclose(reopened.Volume(), part.Volume(), rel_tol=1e-7),
            "STEP round trip failed",
        )
        report["step_reopened"] = True
        (stage / "history.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(a.output)


if __name__ == "__main__":
    main()
