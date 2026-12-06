"""Learn operation and measurement roles within explicit placement clauses."""

import argparse
from decimal import Decimal
import itertools
import json
from pathlib import Path
import re

import torch
from torch import nn

from .placement import compile_graph, export
from .fixtures import write_json

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/position.pt"
FIELDS = {
    "plate": ("width", "depth", "thickness"),
    "hole": ("diameter", "x", "y"),
    "slot_x": ("length", "width", "x", "y"),
    "slot_y": ("length", "width", "x", "y"),
}
KINDS = tuple(FIELDS)
ROLES = tuple(sorted(set(itertools.chain.from_iterable(FIELDS.values()))))
UNITS = {"mm": Decimal(1), "cm": Decimal(10), "in": Decimal("25.4")}
MEASURE = re.compile(r"(?<![\w.+@/-])([+-]?[0-9]+(?:\.[0-9]+)?)\s*(mm|cm|in)\b", re.I)
DEMO = "Plate width 120 mm, depth 80 mm, thickness 8 mm. Hole diameter 9 mm, X -28 mm, Y +12 mm. Horizontal slot length 24 mm, width 7 mm, X +25 mm, Y -10 mm."


def parse(prompt):
    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 5000 or "@" in prompt:
        raise ValueError("Use a short description with explicit signed X and Y coordinates.")
    clauses = []
    for raw in re.split(r";|\.(?!\d)", prompt.strip().rstrip(".")):
        if re.search(r"(?<!\w)\.\d", raw):
            raise ValueError("Include a leading zero.")
        measures = []

        def replace(m):
            value = Decimal(m[1]) * UNITS[m[2].lower()]
            if abs(value) > 1000 or Decimal(str(float(value))) != value:
                raise ValueError("Measurement exceeds the range or precision limit.")
            measures.append((m[0], float(value)))
            return " @ "

        text = MEASURE.sub(replace, raw.lower())
        if re.search(r"[^a-z@\s,:=()]", text):
            raise ValueError("Use signed decimal mm, cm or in on every value.")
        words = re.findall(r"[a-z]+|@", text)
        if len(measures) not in (3, 4) or len(words) > 96:
            raise ValueError("Each clause needs three or four explicit measurements.")
        if set(words) & set(
            "not except without blind angle degrees left right above below minus negative positive linked shared threaded counterbore countersink".split()
        ):
            raise ValueError(
                "Use absolute signed coordinates from plate center and independent through features only."
            )
        clauses.append((words, measures))
    if not 2 <= len(clauses) <= 17:
        raise ValueError("Supply a plate and one to sixteen openings, one per clause.")
    return clauses


class Network(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embed = nn.Embedding(n, 32, padding_idx=0)
        self.gru = nn.GRU(32, 32, batch_first=True, bidirectional=True)
        self.op = nn.Linear(64, len(KINDS))
        self.role = nn.Linear(64, len(ROLES))

    def forward(self, ids):
        lengths = (ids != 0).sum(1)
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embed(ids), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        encoded = nn.utils.rnn.pad_packed_sequence(self.gru(packed)[0], batch_first=True)[0]
        return self.op(encoded.sum(1) / lengths[:, None]), self.role(encoded)


def decode(op, roles):
    # Maximize the joint logit sum over an operation and a bijection to its fields.
    options = []
    for k, fields in FIELDS.items():
        if len(fields) != len(roles):
            continue
        for order in itertools.permutations(fields):
            score = op[KINDS.index(k)] + sum(
                row[ROLES.index(f)] for row, f in zip(roles, order, strict=True)
            )
            options.append((score, k, order))
    if not options:
        raise ValueError("Unsupported number of dimensions.")
    _, kind, order = max(options)
    return kind, order


class Predictor:
    def __init__(self, model, vocab):
        self.model = model.eval()
        self.vocab = vocab

    @torch.inference_mode()
    def inspect(self, prompt):
        parameters = {}
        openings = []
        bindings = []
        stock = False
        unknown = set()
        scores = []
        kinds = []
        for clause, (words, measures) in enumerate(parse(prompt), 1):
            unknown.update(set(words) - self.vocab.keys())
            ids = torch.tensor([[self.vocab.get(w, 1) for w in words]])
            op, r = self.model(ids)
            roles = r[0, ids[0] == self.vocab["@"]]
            kind, order = decode(op[0].tolist(), roles.tolist())
            kinds.append(kind)
            scores.append(float(op[0].softmax(0)[KINDS.index(kind)]))
            if kind == "plate":
                if stock:
                    raise ValueError("More than one clause was interpreted as stock.")
                stock = True
                prefix = ""
            else:
                feature = dict(kind=kind)
                openings.append(feature)
                prefix = f"f{len(openings)}_"
            for i, (field, (source, value)) in enumerate(zip(order, measures, strict=True), 1):
                key = prefix + field
                parameters[key] = value
                if prefix:
                    feature[field] = key
                scores.append(float(roles[i - 1].softmax(0)[ROLES.index(field)]))
                bindings.append(
                    dict(parameter=key, clause=clause, mention=i, source=source, mm=value)
                )
        request = dict(parameters=parameters, openings=openings, edits=[])
        if not stock:
            raise ValueError("No stock clause was recognized.")
        compile_graph(request)
        warnings = []
        if unknown:
            warnings.append("Unfamiliar words may be ignored — " + ", ".join(sorted(unknown)))
        if min(scores) < 0.8:
            warnings.append("A selected operation or field has a weak local score.")
        return dict(
            request=request, bindings=bindings, warnings=warnings, score=min(scores), kinds=kinds
        )

    def predict(self, prompt):
        return self.inspect(prompt)["request"]


def load(path=WEIGHTS):
    torch.set_num_threads(1)
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["schema"] != 1 or data["fields"] != FIELDS:
        raise ValueError("Incompatible placement weights.")
    model = Network(len(data["vocab"]) + 2)
    model.load_state_dict(data["weights"])
    return Predictor(model, data["vocab"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["predict"])
    p.add_argument("prompt")
    p.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    p.add_argument(
        "--edit",
        action="append",
        default=[],
        help="independent parameter change in mm, e.g. f1_x=-20",
    )
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--reviewed",
        action="store_true",
        help="confirm a previously inspected warning-bearing prediction",
    )
    a = p.parse_args()
    try:
        result = load(a.checkpoint).inspect(a.prompt)
        request = result["request"]
        for command in a.edit:
            name, value = command.split("=", 1)
            if name not in request["parameters"]:
                raise ValueError("Unknown edit parameter.")
            request["edits"].append({name: float(value)})
        compile_graph(request)
        print(json.dumps(result, indent=2))
        if a.output:
            if result["warnings"] and not a.reviewed:
                raise ValueError(
                    "Review the proposal first. Pass --reviewed only if the interpretation is correct."
                )
            export(request, a.output)
            write_json(a.output / "prediction.json", dict(prompt=a.prompt, **result))
            print("Verified the proposed geometry. Check the interpretation before use.")
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
