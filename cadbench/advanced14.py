"""Learn one operation and its unordered dimension assignments per plate sentence."""

from functools import lru_cache
from pathlib import Path
import re

import torch
from torch import nn
from . import dialog10, draft13, advanced14_words as words
from .hybrid_native import require
from .unified_geometry import GEOMETRY_SIZES

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/advanced14.pt"
KINDS = (
    "counterbore",
    "countersink",
    "bored_boss",
    "recessed_boss",
    "slot_x",
    "slot_y",
    "hole",
    "pocket",
    "boss",
    "rectangle",
)
ROLES = (
    "x",
    "y",
    "left",
    "right",
    "top",
    "bottom",
    "diameter",
    "height",
    "bore",
    "mouth",
    "recess",
    "length",
    "width",
    "count_x",
    "count_y",
    "pitch_x",
    "pitch_y",
)
EDGES = {
    "left": ("x", "width", -1),
    "right": ("x", "width", 1),
    "bottom": ("y", "depth", -1),
    "top": ("y", "depth", 1),
}
MAX_FIELDS = 11
MAX_WORDS = 10
NUMBER = re.compile(rf'([+-]?{dialog10.NUMBER})\s*(mm|cm|inches|inch|in|")?(?![a-z])')
STOCK = re.compile(
    r"plate (\d+(?:\.\d+)?) *(?:x|by) *(\d+(?:\.\d+)?) *(?:x|by) *(\d+(?:\.\d+)?) *mm"
)
ASK = "Use one feature per sentence and separate each named measurement with a comma."


def eligible(text):
    if not isinstance(text, str) or not 0 < len(text) <= 6000:
        return False
    first, *lines = draft13.clauses(text)
    if not STOCK.fullmatch(first) or not lines:
        return False
    # Explicit alternatives and links belong to the earlier conversation readers.
    if re.search(r"\b(or|linked|same as|opposite of)\b", text, re.I):
        return False
    return all(
        line.count(",") >= 2 and any(is_title(chunk.split()) for chunk in line.split(","))
        for line in lines
    )


def is_title(tokens):
    if tokens and tokens[0] in words.VERBS:
        tokens = tokens[1:]
    return words.signature(tokens) in words.NOUN


def phrases(line):
    fields = [x.strip() for x in line.split(",")]
    require(4 <= len(fields) <= MAX_FIELDS, ASK)
    result = []
    for field in fields:
        matches = list(NUMBER.finditer(field))
        require(len(matches) <= 1, ASK)
        m = matches[0] if matches else None
        tokens = (NUMBER.sub(" number ", field)).split()
        require(
            0 < len(tokens) <= MAX_WORDS
            and all(re.fullmatch("[a-z]+", t) for t in tokens)
            and "number" not in field,
            ASK,
        )
        require(
            words.signature(tokens) in words.FIELD if m else is_title(tokens),
            "Use one unambiguous cue per phrase. " + ASK,
        )
        result.append((tokens, m))
    require(sum(m is None for _, m in result) == 1, ASK)
    return result


class Net(nn.Module):
    """Phrase word counts with self-attention across the unordered operation fields."""

    def __init__(self, vocab_size, width=48):
        super().__init__()
        self.words = nn.Embedding(vocab_size, width, padding_idx=0)
        layer = nn.TransformerEncoderLayer(width, 4, 96, dropout=0.05, batch_first=True)
        self.context = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.kind = nn.Linear(width, len(KINDS))
        self.role = nn.Linear(width, len(ROLES))

    def forward(self, x):
        hidden = self.context(self.words(x).sum(2), src_key_padding_mask=x[:, :, 0] == 0)
        return self.kind(hidden), self.role(hidden)


def encode(groups, vocab):
    x = torch.zeros((MAX_FIELDS, MAX_WORDS), dtype=torch.long)
    for i, (tokens, _) in enumerate(groups):
        require(all(t in vocab for t in tokens), "Unrecognized wording. " + ASK)
        x[i, : len(tokens)] = torch.tensor([vocab[t] for t in tokens])
    return x


@lru_cache(maxsize=3)
def load(path, mtime):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["schema"] == "advanced14.v1", "Choose an advanced Gen-14 checkpoint.")
    vocab = state["vocab"]
    net = Net(len(vocab) + 1)
    net.load_state_dict(state["model"])
    return net.eval(), vocab


def interpret(line, assignments):
    groups = phrases(line)
    require(len(groups) == len(assignments), ASK)
    dims = {}
    for (_, m), label in zip(groups, assignments, strict=True):
        if not m:
            require(label in KINDS, ASK)
            kind = label
            verb = next(t[0] for t, m0 in groups if not m0)
            require(
                verb not in ("cut", "drill") or kind not in ("boss", "bored_boss", "recessed_boss"),
                "Clarify whether to add or remove material.",
            )
            continue
        require(label in ROLES and label not in dims, "Unexpected or duplicate measurement. " + ASK)
        if label.startswith("count_"):
            require(
                m[2] is None and m[1].isdigit() and 2 <= int(m[1]) <= 16,
                "Give an integer count from 2 to 16 including the first instance.",
            )
            dims[label] = int(m[1])
        else:
            value = dialog10.length(m[0].strip())
            require(
                abs(value) <= 1000 and (label in ("x", "y") or value > 0),
                "Use positive lengths and signed centre coordinates within ±1000 mm.",
            )
            dims[label] = value
    anchors = []
    for choices in [("x", "left", "right"), ("y", "bottom", "top")]:
        found = [k for k in choices if k in dims]
        require(
            len(found) == 1, "Give one X and one Y position, measured from centre or a named edge."
        )
        anchors.extend(found)
    expected = set(anchors) | set(GEOMETRY_SIZES[kind])
    for axis in "xy":
        if "count_" + axis in dims:
            expected.update(("count_" + axis, "pitch_" + axis))
    require(
        expected == dims.keys(),
        "Check feature sizes and supply both count and spacing for each repeated axis.",
    )
    return kind, dims, anchors


def replay(candidate):
    """Rebind copied numbers to predicted labels and lower to an editable affine graph."""
    t = candidate["trace"]
    first, *lines = draft13.clauses(t["prompt"])
    stock = STOCK.fullmatch(first)
    require(stock and 1 <= len(lines) <= 16 and len(lines) == len(t["operations"]), ASK)
    p = dict(zip(("width", "depth", "thickness"), map(float, stock.groups()), strict=True))
    features = []
    links = {}
    for line, step in zip(lines, t["operations"], strict=True):
        kind, dims, anchors = interpret(line, step["labels"])
        pref = f"f{len(features) + 1}_"
        for k, v in dims.items():
            if not k.startswith("count_"):
                p[pref + k] = v
        for edge in anchors:
            if edge in EDGES:
                axis, size, sign = EDGES[edge]
                links[pref + axis] = dict(
                    terms=[
                        dict(source=size, scale=sign / 2),
                        dict(source=pref + edge, scale=-sign),
                    ],
                    offset=0,
                )
        for j in range(dims.get("count_y", 1)):
            for i in range(dims.get("count_x", 1)):
                require(len(features) < 16, "At most sixteen expanded features.")
                f = dict(kind=kind, mirror="none", x_from="center", y_from="center")
                for k in ("x", "y", *GEOMETRY_SIZES[kind]):
                    key = f[k] = f"f{len(features) + 1}_{k}"
                    if i or j:
                        n = {"x": i, "y": j}.get(k, 0)
                        base = dict(source=pref + k, scale=1)
                        links[key] = (
                            dict(terms=[base, dict(source=pref + "pitch_" + k, scale=n)], offset=0)
                            if n
                            else dict(**base, offset=0)
                        )
                features.append(f)
    q = dict(parameters=p, features=features, edits=[])
    if links:
        q["relations"] = links
    try:
        dialog10.validate(q)
    except (ArithmeticError, RuntimeError) as exc:
        raise ValueError("Cannot verify this solid.") from exc
    return q


@torch.inference_mode()
def predict(text, path=WEIGHTS):
    require(eligible(text), ASK)
    path = Path(path)
    net, vocab = load(path, path.stat().st_mtime_ns)
    lines = draft13.clauses(text)[1:]
    require(len(lines) <= 16, ASK)
    operations = []
    warnings = [
        "Check the inferred operations, edge references and spacing. Copies advance in positive X and Y. Counts include the first instance."
    ]
    for line in lines:
        groups = phrases(line)
        kinds, roles = net(encode(groups, vocab)[None])
        labels = []
        scores = []
        for i, (_, m) in enumerate(groups):
            values, names = (roles, ROLES) if m else (kinds, KINDS)
            score, index = values[0, i].softmax(-1).max(0)
            require(score.item() >= 0.80, "Uncertain operation or measurement. " + ASK)
            labels.append(names[index.item()])
            scores.append(round(score.item(), 5))
        operations.append(dict(labels=labels, scores=scores))
        warnings.append(
            " · ".join(
                f"{raw.strip()} → {label}"
                for raw, label in zip(line.split(","), labels, strict=True)
            )
        )
    a = dict(
        route="advanced14",
        source="Gen-14 operation and placement transformer",
        trace=dict(prompt=text, operations=operations),
        bindings=[],
        questions=[],
        warnings=warnings,
        reading=None,
    )
    return a | dict(request=replay(a))
