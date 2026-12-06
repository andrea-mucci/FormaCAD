"""Predict and compile editable edge distances and mirrored through holes."""

from decimal import Decimal
from itertools import product
from pathlib import Path
import re
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment
from .position import MEASURE, UNITS, ROOT
from .placement import dimensions, loop
from .design import resolve
from .hybrid_native import require

WEIGHTS = ROOT / "weights/relative.pt"
DEMO = "Plate width 120 mm, depth 80 mm, thickness 8 mm. Four mirrored holes, diameter 7 mm, 15 mm from the left edge and 12 mm from the bottom edge."
FIELDS = ("width", "depth", "thickness", "diameter", "x", "y")
CHOICES = {
    "x_from": ("left", "right", "center"),
    "y_from": ("bottom", "top", "center"),
    "mirror": ("none", "x", "y", "both"),
}


def signs(m):
    return product((1, -1) if m in ("x", "both") else (1,), (1, -1) if m in ("y", "both") else (1,))


def centers(request, edit=None):
    p = request["parameters"] | (edit or {})
    k = request["pattern"]
    x = {"left": p["x"] - p["width"] / 2, "right": p["width"] / 2 - p["x"], "center": p["x"]}[
        k["x_from"]
    ]
    y = {"bottom": p["y"] - p["depth"] / 2, "top": p["depth"] / 2 - p["y"], "center": p["y"]}[
        k["y_from"]
    ]
    return [(a * x, b * y) for a, b in signs(k["mirror"])]


def compile_graph(request):
    require(
        isinstance(request, dict)
        and set(request) in ({"parameters", "pattern"}, {"parameters", "pattern", "edits"}),
        "expected parameters and pattern",
    )
    p = request["parameters"]
    dimensions(p)
    require(set(p) == set(FIELDS), "wrong parameter set")
    k = request["pattern"]
    require(
        isinstance(k, dict)
        and k.keys() == CHOICES.keys()
        and all(k[name] in options for name, options in CHOICES.items()),
        "invalid anchor or reflection",
    )
    x = {"left": "(x-width/2)", "right": "(width/2-x)", "center": "x"}[k["x_from"]]
    y = {"bottom": "(y-depth/2)", "top": "(depth/2-y)", "center": "y"}[k["y_from"]]
    outer = [
        ["-width/2", "-depth/2"],
        ["width/2", "-depth/2"],
        ["width/2", "depth/2"],
        ["-width/2", "depth/2"],
        ["-width/2", "-depth/2"],
    ]
    loops = [outer]
    profiles = [["rect", 0, 0, "width/2-0.005", "depth/2-0.005"]]
    guards = [dict(type="nested", profiles=profiles)]
    for field in FIELDS:
        if field in ("x", "y") and k[field + "_from"] == "center":
            continue
        guards.append(
            dict(
                type="positive",
                expression=field + "-0.01",
                reason="expected a positive length or edge distance",
            )
        )
    for a, b in signs(k["mirror"]):
        cx = ("-" if a < 0 else "") + x
        cy = ("-" if b < 0 else "") + y
        loops.append(loop(dict(kind="hole", diameter="diameter", x=cx, y=cy)))
        profiles.append(["circle", cx, cy, "diameter/2+0.005", "diameter/2+0.005"])
    graph = dict(
        parameters=p,
        nodes=[dict(id="plate", op="extrude", loops=loops, z=0, h="thickness")],
        final="plate",
        metadata=dict(units="mm", guards=guards),
    )
    resolve(graph)
    edits = request.get("edits", [])
    require(isinstance(edits, list) and len(edits) <= 16, "expected independent dimension edits")
    for edit in edits:
        dimensions(edit)
        require(edit.keys() <= p.keys() and p | edit != p, "unknown or unchanged edit")
        resolve(graph, edit)
    return graph


def oracle(request, edit):
    from .placement import oracle as direct

    p = request["parameters"] | edit
    openings = []
    for i, (x, y) in enumerate(centers(request, edit)):
        a, b = f"cx{i}", f"cy{i}"
        p[a], p[b] = x, y
        openings.append(dict(kind="hole", x=a, y=b, diameter="diameter"))
    return direct(dict(parameters=p, openings=openings), {})


def parse(prompt):
    require(
        isinstance(prompt, str) and 1 <= len(prompt) <= 1800 and "@" not in prompt,
        "expected short prompt without slot markers",
    )
    mentions = []

    def sub(m):
        n = Decimal(m[1]) * UNITS[m[2].lower()]
        require(abs(n) <= 1000 and Decimal(str(float(n))) == n, "invalid precision or range")
        mentions.append((m[0], float(n)))
        return " @ "

    text = MEASURE.sub(sub, prompt.lower())
    require(
        len(mentions) == 6 and not re.search(r"[^a-z@\s.,:;=()]", text),
        "supply six decimal measurements with mm, cm or in",
    )
    words = re.findall("[a-z]+|@", text)
    require(
        len(words) <= 128
        and not set(words)
        & set("not except without blind threaded slot angled counterbore countersink".split()),
        "unsupported wording or operation",
    )
    return words, mentions


class Network(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embed = nn.Embedding(n, 32, padding_idx=0)
        self.local = nn.Conv1d(32, 48, 7, padding=3)
        self.context = nn.Conv1d(48, 48, 3, padding=1)
        self.heads = nn.ModuleList(nn.Linear(48, len(v)) for v in CHOICES.values())
        self.role = nn.Linear(48, len(FIELDS))

    def forward(self, ids):
        if self.training:
            ids = ids.masked_fill((ids > 2) & (torch.rand(ids.shape) < 0.035), 1)
        mask = (ids == 0).unsqueeze(1)
        x = torch.nn.functional.gelu(self.local(self.embed(ids).transpose(1, 2))).masked_fill(
            mask, 0
        )
        h = torch.nn.functional.gelu(self.context(x))
        pooled = h.masked_fill(mask, -1e6).amax(2)
        return [head(pooled) for head in self.heads], self.role(
            h.transpose(1, 2)[ids == 2]
        ).reshape(len(ids), 6, 6)


class Predictor:
    def __init__(self, model, vocab):
        self.model = model.eval()
        self.vocab = vocab

    @torch.inference_mode()
    def inspect(self, prompt):
        words, mentions = parse(prompt)
        heads, roles = self.model(torch.tensor([[self.vocab.get(w, 1) for w in words]]))
        pattern = {
            k: choices[int(h.argmax())]
            for (k, choices), h in zip(CHOICES.items(), heads, strict=True)
        }
        scores = [float(h.softmax(1).max()) for h in heads]
        _, assignment = linear_sum_assignment(-roles[0].numpy())
        bindings = []
        params = {}
        for i, (source, value) in enumerate(mentions):
            j = int(assignment[i])
            field = FIELDS[j]
            scores.append(float(roles[0, i].softmax(0)[j]))
            bindings.append(dict(parameter=field, mention=i + 1, source=source, mm=value))
            params[field] = value
        request = dict(parameters=params, pattern=pattern, edits=[])
        compile_graph(request)
        warnings = []
        unknown = sorted(set(words) - self.vocab.keys())
        if unknown:
            warnings.append("Unfamiliar words may be ignored — " + ", ".join(unknown))
        if min(scores) < 0.8:
            warnings.append("Weak local label score. Check anchors, hole count and dimensions.")
        return dict(request=request, bindings=bindings, warnings=warnings, score=min(scores))

    def predict(self, prompt):
        return self.inspect(prompt)["request"]


def load(path=WEIGHTS):
    torch.set_num_threads(1)
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["choices"] == CHOICES and state["fields"] == FIELDS, "wrong relative weights")
    net = Network(len(state["vocab"]) + 2)
    net.load_state_dict(state["weights"])
    return Predictor(net, state["vocab"])


def export(request, out):
    from .design import build, compare_shapes
    from .fixtures import write_json, write_rows
    from .hybrid_native import check, graph_digest, native_batch
    from .phase1 import read_shape

    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError("choose a fresh destination")
    graph = compile_graph(request)
    edits = request.get("edits", [])
    refs = []
    for edit in [{}, *edits]:
        target = oracle(request, edit)
        require(
            compare_shapes(target, build(graph, edit or None)[0])["ok"],
            "sketch differs from independent cuts",
        )
        refs.append(target)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "request.json", request)
    write_json(out / "design.json", graph)
    (out / "part.py").write_text(resolve(graph)[1])
    manifest = out / "job.jsonl"
    write_rows(manifest, [dict(id=".", job=dict(graph, edits=edits))])
    failure = native_batch(manifest, 180)
    if failure:
        raise ValueError(failure)
    result = dict(ok=False, graph_sha256=graph_digest(graph), checks=[])
    check(dict(graph=graph, edits=edits), out, None, result)
    for probe, target in zip(result["checks"], refs, strict=True):
        match = compare_shapes(target, read_shape(out / probe["step"]))
        require(match["ok"], "native STEP differs from independent cuts")
        probe["oracle_relative_difference"] = match["relative_difference"]
    write_json(out / "result.json", result)
    return result
