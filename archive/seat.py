"""Neural parser for top-face stepped and tapered through holes with explicit links."""

import argparse
from decimal import Decimal
import itertools
import json
from pathlib import Path
import re

import torch
from torch import nn

from .machining import compile_graph, export
from .fixtures import write_json

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/seat.pt"
DEMO = "Plate width 120 mm, depth 80 mm, thickness 14 mm. Counterbore X -28 mm, Y 12 mm, bore diameter 6 mm, mouth diameter 13 mm, recess depth 4 mm. Countersink 90 degrees X 25 mm, Y -10 mm, same bore as previous, same mouth as previous."
FIELDS = {
    "plate": ("width", "depth", "thickness"),
    "counterbore": ("x", "y", "diameter", "mouth", "recess"),
    "taper": ("x", "y", "diameter", "mouth", "recess"),
    "right_angle": ("x", "y", "diameter", "mouth"),
}
KINDS = tuple(FIELDS)
ROLES = tuple(sorted(set(itertools.chain.from_iterable(FIELDS.values()))))
UNITS = {
    "mm": Decimal(1),
    "cm": Decimal(10),
    "in": Decimal("25.4"),
    "inch": Decimal("25.4"),
    "inches": Decimal("25.4"),
}
MARK = re.compile(
    r"(?<![\w.+@/-])([+-]?[0-9]+(?:\.[0-9]+)?)\s*(mm|cm|inches|inch|in)\b|\b(same|shared|reuse|match|matching|linked|repeat)\b",
    re.I,
)
ANGLE = re.compile(r"(?<![\w.+/-])90(?:\.0+)?\s*(?:°|-?degrees?\b)(?:\s+included\s+angle\b)?", re.I)


def parse(prompt):
    if (
        not isinstance(prompt, str)
        or not 1 <= len(prompt) <= 6000
        or any(c in prompt for c in "@#")
    ):
        raise ValueError("Supply one clause per feature with unit-labelled dimensions.")
    clauses = []
    for raw in re.split(r";|\.(?!\d)", prompt.strip().rstrip(".")):
        if len(ANGLE.findall(raw)) > 1:
            raise ValueError("Only one included angle per feature.")
        raw = ANGLE.sub(" rightangle ", raw)
        if re.search(r"[-+]\s+\d", raw):
            raise ValueError("Keep the sign next to the number.")
        mentions = []

        def replace(m):
            if m[3]:
                mentions.append((m[0], None))
                return " # "
            value = Decimal(m[1]) * UNITS[m[2].lower()]
            if abs(value) > 1000 or Decimal(str(float(value))) != value:
                raise ValueError("Measurement exceeds size or precision limit.")
            mentions.append((m[0], float(value)))
            return " @ "

        text = MARK.sub(replace, raw.lower())
        if re.search(r"[^a-z@#\s,:=()]", text):
            raise ValueError(
                "Use signed decimal lengths and explicit units. Only a 90 degree included angle is supported."
            )
        words = re.findall("[a-z]+|[@#]", text)
        if not 3 <= len(mentions) <= 5 or len(words) > 100:
            raise ValueError(
                "A plate needs three dimensions. Supply X, Y, bore and mouth for every seat, plus depth unless the angle is 90 degrees."
            )
        if set(words) & set(
            "not without except blind thread threaded tilted angle angles degrees bottom first next minus negative left right above below".split()
        ):
            raise ValueError(
                "Use absolute coordinates, top through holes and links only to the preceding hole."
            )
        clauses.append((words, mentions))
    if not 2 <= len(clauses) <= 17:
        raise ValueError("One plate and one to sixteen holes are supported.")
    return clauses


class Network(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embed = nn.Embedding(n, 32, padding_idx=0)
        self.conv = nn.Sequential(
            nn.Conv1d(32, 48, 5, padding=2), nn.GELU(), nn.Conv1d(48, 48, 3, padding=1), nn.GELU()
        )
        self.op = nn.Linear(48, len(KINDS))
        self.role = nn.Linear(96, len(ROLES))

    def forward(self, ids):
        if self.training:
            ids = ids.masked_fill((ids > 3) & (torch.rand(ids.shape) < 0.035), 1)
        h = self.conv(self.embed(ids).transpose(1, 2))
        g = h.masked_fill((ids == 0)[:, None, :], -1e6).amax(2)
        return self.op(g), self.role(
            torch.cat((h.transpose(1, 2), g[:, None, :].expand(-1, h.shape[-1], -1)), 2)
        )


def decode(op, role, angle):
    opts = []
    for kind, fields in FIELDS.items():
        if len(fields) != len(role) or angle != (kind == "right_angle"):
            continue
        for order in itertools.permutations(fields):
            opts.append(
                (
                    op[KINDS.index(kind)]
                    + sum(r[ROLES.index(f)] for r, f in zip(role, order, strict=True)),
                    kind,
                    order,
                )
            )
    if not opts:
        raise ValueError("State a recess depth or an explicit 90 degree countersink, never both.")
    return max(opts)[1:]


class Predictor:
    def __init__(self, model, vocab):
        self.model = model.eval()
        self.vocab = vocab

    @torch.inference_mode()
    def inspect(self, prompt):
        parameters = {}
        holes = []
        bindings = []
        unknown = set()
        scores = []
        stock = False
        for i, (words, mentions) in enumerate(parse(prompt), 1):
            unknown.update(set(words) - self.vocab.keys())
            op, roles = self.model(torch.tensor([[self.vocab.get(w, 1) for w in words]]))
            selected = roles[0, [w in ("@", "#") for w in words]]
            kind, order = decode(op[0].tolist(), selected.tolist(), "rightangle" in words)
            # Reject an explicit conflict rather than silently changing the machining instruction.
            if (set(words) & {"counterbore", "counterbored"} and kind != "counterbore") or (
                set(words) & {"countersink", "countersunk"} and kind not in ("taper", "right_angle")
            ):
                raise ValueError("Operation conflicts with the dimensions or inferred profile.")
            scores.append(float(op[0].softmax(0)[KINDS.index(kind)]))
            if kind == "plate":
                if stock:
                    raise ValueError("More than one plate.")
                stock = True
                prefix = ""
            else:
                prefix = f"h{len(holes) + 1}_"
                hole = dict(kind="counterbore" if kind == "counterbore" else "countersink")
            for j, (field, (source, value)) in enumerate(zip(order, mentions, strict=True), 1):
                shared = value is None
                if shared:
                    if (
                        not prefix
                        or not holes
                        or field not in ("diameter", "mouth", "recess")
                        or field not in holes[-1]
                    ):
                        raise ValueError(
                            "Link only an existing bore, mouth or recess of the preceding hole."
                        )
                    key = holes[-1][field]
                else:
                    key = prefix + field
                    parameters[key] = value
                if prefix:
                    hole[field] = key
                bindings.append(
                    dict(
                        clause=i,
                        mention=j,
                        source=source,
                        field=field,
                        parameter=key,
                        mm=parameters[key],
                        shared=shared,
                    )
                )
                scores.append(float(selected[j - 1].softmax(0)[ROLES.index(field)]))
            if prefix:
                holes.append(hole)
        if not stock:
            raise ValueError("Missing plate.")
        request = dict(parameters=parameters, holes=holes, edits=[])
        compile_graph(request)
        warnings = []
        if unknown:
            warnings.append("Review unfamiliar terms (" + ", ".join(sorted(unknown)) + ").")
        if min(scores) < 0.8:
            warnings.append("A feature or dimension assignment has a low score.")
        return dict(request=request, bindings=bindings, warnings=warnings, score=min(scores))

    def predict(self, prompt):
        return self.inspect(prompt)["request"]


def load(path=WEIGHTS):
    torch.set_num_threads(1)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["schema"] != 1 or state["fields"] != FIELDS:
        raise ValueError("Incompatible seat weights.")
    net = Network(len(state["vocab"]) + 2)
    net.load_state_dict(state["weights"])
    return Predictor(net, state["vocab"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    p.add_argument("--edit", action="append", default=[])
    p.add_argument("--output", type=Path)
    p.add_argument("--reviewed", action="store_true")
    a = p.parse_args()
    try:
        prediction = load(a.checkpoint).inspect(a.prompt)
        req = prediction["request"]
        for command in a.edit:
            key, value = command.split("=", 1)
            if key not in req["parameters"]:
                raise ValueError("Unknown parameter.")
            req["edits"].append({key: float(value)})
        compile_graph(req)
        print(json.dumps(prediction, indent=2))
        if a.output:
            if not a.reviewed:
                p.error(
                    "Inspect the proposal, then pass --reviewed to confirm the dimensions and links."
                )
            export(req, a.output)
            write_json(a.output / "prediction.json", dict(prompt=a.prompt, **prediction))
    except (ValueError, OSError) as exc:
        p.error(str(exc))
