"""Generate ordered sketches, argument ownership and live links from one prompt."""

from decimal import Decimal
from functools import lru_cache
import math
from pathlib import Path
import re

import torch
from torch import nn

from .hybrid_native import require
from .whole6 import TOKEN, TRIPLE

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/whole7.pt"
SMALL = WEIGHTS.with_name("whole7_small.pt")
FIELDS = dict(
    plate=("width", "depth", "thickness"),
    hole=("x", "y", "diameter"),
    rectangle=("x", "y", "length", "width"),
    pocket=("x", "y", "diameter", "recess"),
    boss=("x", "y", "diameter", "height"),
)
OPS = ["start", "end", *FIELDS]
ROLES = sorted(set().union(*FIELDS.values()))
LINKS = ["copy", "same1", "same2", "opposite1", "opposite2"]
LIMIT = 84
ASK = (
    "Specify a plate and two or three separate holes, rectangular windows, cylindrical "
    "pockets or bosses. Label center X, Y and sizes with units, or reference an earlier feature."
)
ALIASES = dict(
    slab="plate",
    bore="hole",
    rectangular="rectangle",
    dia="diameter",
    centre="center",
    centred="center",
    centered="center",
    matching="same",
    operation="feature",
    negative="opposite",
)
FILL = set(
    "a an the please start begin with make use need want i this base stock and then next finally now at of to as equal is its center add put place give".split()
)
VERBS = {
    "drill": ("hole", "pocket"),
    "cut": ("rectangle", "hole", "pocket"),
    "mill": ("rectangle", "hole", "pocket"),
    "raise": ("boss",),
}
MM = {"mm": "1", "cm": "10", "in": "25.4"}


def tokens(text):
    require(isinstance(text, str) and 0 < len(text) <= 6000, ASK)
    text = TRIPLE.sub(r"width \1 \4 depth \2 \4 thickness \3 \4", text.lower())
    text = re.sub(r"\brectangular (?:through )?(?:window|opening|cutout|cut)\b", "rectangle", text)
    text = re.sub(r"\bthrough (hole|rectangle)\b", r"\1", text)
    text = re.sub(r"\bcylindrical (boss|pocket)\b", r"\1", text)
    text = re.sub(r"\blinked\s+to\s+(?=(?:feature|operation)\b)", "same as ", text)
    words, values = [], {}
    operation = None
    for m in TOKEN.finditer(text):
        if m["num"]:
            if m["unit"]:
                values[len(words)] = [m["num"], m["unit"]]
                words.append("<length>")
            else:
                require(m["num"] in ("1", "2"), ASK)
                values[len(words)] = None
                words.append("ref" + m["num"])
        else:
            t = ALIASES.get(m[0], m[0])
            if t in FIELDS:
                operation = t
            # Plate depth and pocket depth are distinct editable fields.
            if operation == "pocket" and t == "depth":
                t = "recess"
            if t not in FILL and t not in ",.:;=#":
                words.append(t)
    require(0 < len(words) <= LIMIT and values, ASK)
    return words, values


def alignment(words, values):
    """Read explicit evidence for training alignment and a fail-closed inference veto."""
    ops, args = [], []
    i = 0
    while i < len(words):
        verb = words[i] if words[i] in VERBS else None
        i += int(verb is not None)
        require(i < len(words), ASK)
        word = words[i]
        if word in FIELDS:
            require(verb is None or word in VERBS[verb], ASK)
            ops.append(word)
            i += 1
            continue
        require(not verb and ops and word in FIELDS[ops[-1]], ASK)
        i += 1
        require(i < len(words), ASK)
        link = "copy"
        if words[i] in ("same", "opposite"):
            require(
                i + 2 < len(words)
                and words[i + 1] == "feature"
                and words[i + 2] in ("ref1", "ref2"),
                ASK,
            )
            link = words[i] + words[i + 2][-1]
            i += 2
        else:
            require(words[i] == "<length>", ASK)
        require(i in values, ASK)
        args.append(dict(owner=len(ops) - 1, field=word, link=link, value=values[i]))
        i += 1
    require(len(args) == len(values), ASK)
    return dict(operations=ops, arguments=args)


def name(owner, field):
    return f"f{owner}_{field}" if owner else field


def lower(trace, *, max_features=3):
    ops = trace["operations"]
    require(
        3 <= len(ops) <= max_features + 1
        and ops[0] == "plate"
        and all(k in FIELDS and k != "plate" for k in ops[1:]),
        ASK,
    )
    links = {
        "copy",
        *(f"{prefix}{i}" for prefix in ("same", "opposite") for i in range(1, max_features)),
    }
    parameters, relations, bindings = {}, {}, []
    required = {(i, k) for i, op in enumerate(ops) for k in FIELDS[op]}
    for arg in trace["arguments"]:
        i, k, link, value = (arg[t] for t in ("owner", "field", "link", "value"))
        require((i, k) in required and link in links, ASK)
        required.remove((i, k))
        key = name(i, k)
        if link == "copy":
            require(
                isinstance(value, list) and len(value) == 2 and value[1] in ("mm", "cm", "in"), ASK
            )
            n, u = value
            require(
                isinstance(n, str)
                and len(n) <= 24
                and re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", n),
                ASK,
            )
            v = float(Decimal(n) * Decimal(MM[u]))
            require(math.isfinite(v) and abs(v) <= 10000, ASK)
            parameters[key] = v
            bindings.append(dict(parameter=key, field=key, source=" ".join(value)))
        else:
            j = int(link[-1])
            sign = -1 if link.startswith("opposite") else 1
            require(
                value is None and j < i and k in FIELDS[ops[j]] and (sign == 1 or k in ("x", "y")),
                ASK,
            )
            relations[key] = dict(source=name(j, k), scale=sign, offset=0)
    require(not required, ASK)
    features = [
        dict(
            kind=op,
            mirror="none",
            x_from="center",
            y_from="center",
            **{k: name(i, k) for k in FIELDS[op]},
        )
        for i, op in enumerate(ops[1:], 1)
    ]
    request = dict(parameters=parameters, features=features, edits=[])
    if relations:
        request["relations"] = relations
    return dict(
        route="whole7",
        trace=trace,
        request=request,
        bindings=bindings,
        questions=[],
        warnings=[],
        source="multi-feature transformer",
        reading=None,
    )


def replay(a):
    return lower(a["trace"])["request"]


class Model(nn.Module):
    def __init__(self, n, small=False):
        super().__init__()
        d, depth = (40, 1) if small else (160, 2)
        self.embed = nn.Embedding(n, d, padding_idx=0)
        self.pos = nn.Embedding(LIMIT, d)
        self.local = nn.Conv1d(d, d, 5, padding=2)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, 2 * d, 0.05, batch_first=True),
            depth,
            enable_nested_tensor=False,
        )
        self.heads = nn.ModuleList(nn.Linear(d, k) for k in (4, len(ROLES), len(LINKS)))
        self.op = nn.Embedding(len(OPS), d)
        self.step = nn.Embedding(5, d)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d, 4, 2 * d, 0.05, batch_first=True), depth
        )
        self.out = nn.Linear(d, len(OPS))

    def encode(self, x):
        h = self.embed(x)
        h = (
            h
            + self.local(h.transpose(1, 2)).transpose(1, 2)
            + 0.35 * self.pos(torch.arange(x.shape[1], device=x.device))
        )
        return self.encoder(h, src_key_padding_mask=x.eq(0))

    def decode(self, h, pad, prefix):
        n = prefix.shape[1]
        t = self.op(prefix) + self.step(torch.arange(n, device=h.device))
        mask = torch.ones(n, n, dtype=torch.bool, device=h.device).triu(1)
        return self.out(self.decoder(t, h, tgt_mask=mask, memory_key_padding_mask=pad))


@lru_cache(maxsize=4)
def load(path=WEIGHTS):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = Model(len(obj["vocab"]) + 1, obj["small"])
    model.load_state_dict(obj["state"])
    return model.eval(), obj["vocab"]


@torch.inference_mode()
def generate(words, values, path=WEIGHTS):
    model, vocab = load(path)
    require(all(t in vocab for t in words), ASK)
    x = torch.tensor([[vocab[t] for t in words]])
    h = model.encode(x)
    prefix = [0]
    scores = []
    for _ in range(5):
        prob, idx = model.decode(h, x.eq(0), torch.tensor([prefix]))[0, -1].softmax(-1).max(0)
        scores.append(float(prob))
        if OPS[int(idx)] == "end":
            break
        prefix.append(int(idx))
    else:
        raise ValueError("Unterminated multi-feature program.")
    outputs = []
    for head in model.heads:
        prob, idx = head(h[0, list(values)]).softmax(-1).max(-1)
        scores.extend(prob.tolist())
        outputs.append(idx.tolist())
    args = [
        dict(owner=i, field=ROLES[k], link=LINKS[j], value=v)
        for i, k, j, v in zip(*outputs, values.values(), strict=True)
    ]
    return dict(
        operations=[OPS[i] for i in prefix[1:]], arguments=args, minimum_score=round(min(scores), 6)
    )


def checked(words, values, trace):
    expected = alignment(words, values)
    require(
        all(trace[k] == v for k, v in expected.items()),
        "Predicted program conflicts with explicit dimensions or operations.",
    )
    require(trace["minimum_score"] >= 0.55, "Uncertain multi-feature prediction.")
    return lower(trace)


def predict(text, path=WEIGHTS):
    words, values = tokens(text)
    return checked(words, values, generate(words, values, path))
