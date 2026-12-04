"""Train an optional linear-dimension mention detector on attributed CAD instructions."""

import argparse
import copy
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import urlopen
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import torch
from torch import nn

from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen10/human.json"
WEIGHTS = ROOT / "weights/human10.pt"
PINS = Path(__file__).with_name("human10_sources.json")
MANUAL = "yorikvanhavre/FreeCAD-manual/905578f8aedecc6a7be4d39b0158dda0b96292bb"
CQ = "CadQuery/cadquery/184a985066284c3895dc58499c0b6bcafaaaa15f"
# Each bit describes one numeric candidate in reading order. Include coordinates,
# distances and sizes. Exclude counts, scale factors, directions and UI settings.
CHAPTERS = {
    "bim_modeling": {
        3: "0",
        24: "0",
        28: "1111",
        29: "1111",
        30: "1111",
        31: "1111",
        38: "00",
        39: "01",
        58: "11",
        68: "111",
        72: "011111",
        81: "11111111",
        84: "100001",
        90: "01",
        96: "0000111000",
        103: "00",
        119: "10",
        126: "0",
        138: "0",
        145: "0",
        150: "0",
        213: "000",
        214: "0",
        224: "0",
    },
    "traditional_2d_drafting": {
        1: "0",
        5: "0",
        7: "000",
        30: "00",
        31: "000",
        37: "0",
        42: "11111",
        43: "111",
        44: "0111",
        45: "0",
        49: "1",
        54: "1",
        64: "1" * 13,
        65: "111",
        67: "111",
        69: "00",
        73: "111",
        74: "0",
        75: "111",
        76: "111",
        77: "111",
        78: "111",
        79: "111",
        102: "0",
        122: "0",
        124: "00",
        126: "0",
        130: "0",
        131: "0",
        145: "110",
        161: "0",
        163: "00",
        185: "0",
        191: "0",
        197: "0",
        198: "0",
    },
    "traditional_modeling_the_csg_way": {
        5: "0",
        26: "0",
        35: "0",
        36: "111",
        37: "1",
        38: "1",
        41: "0",
        43: "1",
        44: "1",
        45: "1",
        47: "1",
        60: "00",
        61: "11",
        62: "11",
        63: "11",
        64: "11",
        65: "11",
        66: "11",
        68: "0",
        80: "000",
        81: "11",
        83: "0",
        84: "0000",
        85: "111",
        89: "111",
        93: "000",
        94: "111",
        96: "11",
        100: "111",
        108: "10000111",
        109: "10000111",
        110: "10000111",
        111: "10000111",
        113: "0",
        122: "1",
        124: "000",
        130: "111111",
        136: "1111",
        138: "0",
        145: "0",
        149: "0",
        153: "1",
        175: "0",
    },
    "modeling_for_product_design": {
        5: "000",
        7: "00",
        15: "000",
        19: "0",
        23: "0",
        27: "0",
        36: "1",
        38: "1",
        49: "0",
        52: "1",
        77: "0",
        78: "1",
        79: "1",
        80: "1",
        81: "1",
        89: "111",
        94: "0",
        98: "1",
        100: "11",
        107: "1",
        116: "10",
        125: "11",
        131: "1",
        132: "10",
        139: "1",
        145: "1",
        146: "10",
        154: "0",
        166: "0",
        184: "00",
    },
}
EXTERNAL = {
    "doc/quickstart.rst": {
        37: "111",
        38: "1",
        73: "1",
        106: "1",
        119: "1",
        120: "1",
        121: "1",
        122: "1",
        124: "1",
        127: "0",
    },
    "examples/Ex005_Extruded_Lines_and_Arcs.py": {
        (13, 14): "011",
        (15, 16): "1",
        (17, 20): "111111",
        (21, 23): "11111",
        (28, 29): "111",
    },
    "examples/Ex006_Moving_the_Current_Working_Point.py": {20: "110", 25: "01"},
    "tests/test_cadquery.py": {
        224: "0000",
        258: "0",
        370: "0",
        1018: "00",
        1181: "0",
        1266: "000",
        1290: "1",
        1478: "11",
        1500: "0",
        1609: "0",
        1763: "00",
        2019: "000",
        2790: "00",
        2931: "0",
        3147: "00",
        (3250, 3252): "1111",
        3296: "0",
        3298: "0",
        3300: "0",
        3318: "0",
    },
}
# Exact native addresses. C indexes zero-based sketch constraints. M means
# compare magnitudes because endpoint order can reverse a positive distance.
NATIVE = {
    "traditional_modeling_the_csg_way": (
        "table",
        {
            36: "Box.Length",
            37: "Box.Width",
            38: "Box.Height",
            61: "Box002.Px Box002.Py",
            62: "Box003.Px Box003.Py",
            63: "Box004.Px Box004.Py",
            64: "Box005.Px Box005.Py",
            65: "Box006.Px Box006.Py",
            66: "Box007.Px Box007.Py",
            81: "Cylinder.Radius Cylinder.Height",
            85: "Cylinder.Px Cylinder.Py Cylinder.Pz",
            89: "Cylinder001.Px Cylinder001.Py Cylinder001.Pz",
            94: "Cylinder002.Px Cylinder002.Py Cylinder002.Pz",
            100: "Cylinder003.Px Cylinder003.Py Cylinder003.Pz",
            130: "Box008.Length Box008.Width Box008.Height Box008.Px Box008.Py Box008.Pz",
        },
    ),
    "modeling_for_product_design": (
        "lego",
        {
            36: "Sketch.C9",
            38: "Sketch.C8",
            52: "Pad.Length",
            78: "Sketch001.M8",
            79: "Sketch001.M9",
            80: "Sketch001.M10",
            81: "Sketch001.M11",
            89: "Pocket.Length",
            98: "Sketch002.C0",
            100: "Sketch002.M1",
            107: "Pad001.Length",
            116: "LinearPattern.Length",
            125: "Sketch003.C0 Sketch003.M1",
            131: "Pad002.Length",
            132: "LinearPattern001.Length",
            139: "Sketch004.C1",
            145: "Pocket001.Length",
            146: "LinearPattern002.Length",
        },
    ),
}
NUM = re.compile(r"(?<![\w.])[+-]?(?:\d+\.\d+|\d+|\.\d+)(?!\d)")
UNIT = re.compile(
    r"\s*(millimet(?:er|re)s?|centimet(?:er|re)s?|met(?:er|re)s?|inches|inch|mm|cm|m)\b", re.I
)
SCALES = {"mm": "1", "cm": "10", "m": "1000", "inch": "25.4"}
WIDTH = 1024
SEEDS = (31, 83, 197)


def clean(s):
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)|<[^>]+>", "", s)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"^\s*#\s*(?:\d+[a-z]?\.\s+)?", "", s)
    return " ".join(s.strip().lstrip("* ").replace("**", "").split())


def mentions(text):
    for m in NUM.finditer(text):
        u = UNIT.match(text, m.end())
        unit = None
        if u:
            name = u[1].lower()
            unit = (
                "mm"
                if name.startswith(("mill", "mm"))
                else "cm"
                if name.startswith("c")
                else "inch"
                if name.startswith("in")
                else "m"
            )
        mm = (
            float(Decimal(m[0]) * Decimal(SCALES[unit]))
            if unit
            else (0.0 if Decimal(m[0]) == 0 else None)
        )
        yield dict(start=m.start(), end=m.end(), number=m[0], unit=unit, mm=mm)


def read(source, path, folder):
    data = (
        (folder / path).read_bytes()
        if folder
        else urlopen(f"https://raw.githubusercontent.com/{source}/{path}", timeout=30).read()
    )
    require(
        sha256(data).hexdigest() == json.loads(PINS.read_text())[path],
        f"Changed upstream file {path}",
    )
    return data


def native_value(root, address):
    obj, key = address.split(".")
    props = root.find(f"./ObjectData/Object[@name='{obj}']/Properties")
    if re.fullmatch("[CM][0-9]+", key):
        v = float(list(props.iter("Constrain"))[int(key[1:])].get("Value"))
        return abs(v) if key.startswith("M") else v
    prop = "Placement" if key in ("Px", "Py", "Pz") else key
    return float(
        props.find(f"Property[@name='{prop}']")[0].get(key if prop == "Placement" else "value")
    )


def records(manual=None, cq=None):
    seen = set()
    for group, labels in (CHAPTERS | EXTERNAL).items():
        fc = group in CHAPTERS
        path = f"working_with_freecad/{group}.md" if fc else group
        lines = read(MANUAL if fc else CQ, path, manual if fc else cq).decode().splitlines()
        links = {}
        if group in NATIVE:
            part, links = NATIVE[group]
            with ZipFile(BytesIO(read(MANUAL, f"files/{part}.FCStd", manual))) as z:
                root = ET.fromstring(z.read("Document.xml"))
        for span, bits in labels.items():
            a, b = span if isinstance(span, tuple) else (span, span)
            text = " ".join(clean(s) for s in lines[a - 1 : b])
            key = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
            require(key not in seen, f"Duplicate {path}:{a}")
            seen.add(key)
            found = list(mentions(text))
            require(len(found) == len(bits), f"Check {path}:{a} {bits} {text} {found}")
            for item, bit in zip(found, bits, strict=True):
                item["label"] = int(bit)
            addresses = links.get(a, "").split()
            require(len(addresses) <= len(found), "Missing measurement for native link")
            for item, address in zip(found, addresses):
                v = native_value(root, address)
                require(
                    item["label"] and item["mm"] is not None and abs(item["mm"] - v) < 1e-7,
                    f"Native mismatch {address}: {item}, {v}",
                )
                item["native"] = dict(
                    file=f"files/{part}.FCStd", address=address, value_mm=round(v, 8)
                )
            split = (
                "cadquery"
                if not fc
                else "product"
                if group == "modeling_for_product_design"
                else "train"
            )
            yield dict(
                path=path,
                lines=[a, b],
                split=split,
                text=text,
                text_sha256=sha256(text.encode()).hexdigest(),
                mentions=found,
            )


def features(text, item):
    # Mask magnitudes, file IDs and offsets. Preserve adjacency and local syntax.
    def tokens(t):
        return re.findall(r"[a-z]+|#|[^\w\s]", NUM.sub("#", t.lower()))

    a, b = item["start"], item["end"]
    cues = ["explicit_unit"] if item["unit"] else []
    if b < len(text) and text[b].isalpha():
        cues.append("attached")
    for side, window in [("left", tokens(text[:a])[::-1]), ("right", tokens(text[b:]))]:
        for i, token in enumerate(window[:4]):
            cues.extend([f"{side}{i}:{token}", f"{side}:{token}"])
    x = torch.zeros(WIDTH)
    for cue in cues:
        x[int.from_bytes(sha256(cue.encode()).digest()[:4], "big") % WIDTH] = 1
    # Give the unambiguous written unit its own feature, outside the hash buckets.
    return torch.cat([x, torch.tensor([float(item["unit"] is not None) * 3])])


def synthetic():
    # Fixed contrast corpus. Values cannot identify the class in the feature vectors.
    patterns = {
        "11": [
            "Width 7 mm and depth 5 cm",
            "size 7 by 5",
            "centre at (7, 5)",
            "X: 7, Y: 5",
            "radius 7 and offset 5",
            "extrude 7 mm by 5 mm",
            "7 wide, 5 thick",
            "move x to 7, y to 5",
        ],
        "01": [
            "Add 7 holes of diameter 5mm",
            "feature 7 needs a radius of 5",
            "Repeat 7 times at 5 mm pitch",
            "On step 7, set depth to 5",
            "Use 7 slots, each 5 cm long",
            "Rotate 7 degrees and move 5 mm",
        ],
        "00": [
            "7 faces and 5 edges",
            "version 7 with 5 copies",
            "7 parts and 5 sketches",
            "feature 7 follows feature 5",
            "angle 7°, scale 5",
            "7 points, 5 holes",
            "7 copies, 5 rows",
            "7 solids, 5 vertices",
        ],
    }
    for bits, phrases in patterns.items():
        for text in phrases:
            yield dict(
                text=text,
                mentions=[
                    m | dict(label=int(bit)) for m, bit in zip(mentions(text), bits, strict=True)
                ],
            )


def tensors(rows):
    pairs = [(features(row["text"], m), m["label"]) for row in rows for m in row["mentions"]]
    x, y = zip(*pairs, strict=True)
    return torch.stack(x), torch.tensor(y, dtype=torch.float32)


def network():
    return nn.Sequential(nn.Linear(WIDTH + 1, 24), nn.ReLU(), nn.Linear(24, 1))


def fit(rows, seed):
    x, y = tensors(rows)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = network()
        opt = torch.optim.AdamW(model.parameters(), lr=0.012)
        for _ in range(45):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x).flatten(), y)
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def scores(models, x):
    return torch.stack([m(x).flatten().sigmoid() for m in models]).mean(0).tolist()


def inspect(text, path=WEIGHTS):
    states = torch.load(path, map_location="cpu", weights_only=True)
    require(len(states) == len(SEEDS), "Incomplete mention detector")
    models = []
    for state in states:
        model = network()
        model.load_state_dict(state)
        models.append(model.eval())
    items = list(mentions(text))
    if not items:
        return []
    probs = scores(models, torch.stack([features(text, m) for m in items]))
    return [
        m | dict(distance=p >= 0.5, score=round(p, 5)) for m, p in zip(items, probs, strict=True)
    ]


def metrics(y, p):
    require(len(y) == len(p) and len(y) > 0, "Invalid comparison")
    tp = sum(bool(a and b) for a, b in zip(y, p, strict=True))
    fp = sum(p) - tp
    fn = sum(y) - tp
    return dict(
        n=len(y),
        correct=len(y) - fp - fn,
        missed=fn,
        false_positive=fp,
        f1=round(2 * tp / max(1, 2 * tp + fp + fn), 4),
    )


def evaluate(rows, models):
    items = [m for r in rows for m in r["mentions"]]
    x, y = tensors(rows)
    preds = {"all": [1] * len(y), "explicit_unit": [int(bool(m["unit"])) for m in items]}
    for name, ensemble in models.items():
        preds[name] = [int(p >= 0.5) for p in scores(ensemble, x)]
    for i, item in enumerate(items):
        item["predicted"] = {k: v[i] for k, v in preds.items()}
    result = {k: metrics(y.int().tolist(), p) for k, p in preds.items()}
    for k, metric in result.items():
        metric["exact_passages"] = sum(
            all(m["label"] == m["predicted"][k] for m in r["mentions"]) for r in rows
        )
    return dict(passages=len(rows), positive=int(y.sum()), scores=result)


def run(rows):
    train = [r for r in rows if r["split"] == "train"]
    synth = list(synthetic())
    models = {
        name: [fit(data, s) for s in SEEDS]
        for name, data in [("synthetic", synth), ("historical", train), ("combined", synth + train)]
    }
    result = {
        k: evaluate([r for r in rows if r["split"] == k], models) for k in ["product", "cadquery"]
    }
    # Each fold trains only on the other three manual chapters. This additional
    # diagnostic never updates the released model or its preprocessing.
    folds = {}

    manual = [r for r in rows if r["split"] != "cadquery"]
    for path in sorted({r["path"] for r in manual}):
        held = copy.deepcopy([r for r in manual if r["path"] == path])
        other = [r for r in manual if r["path"] != path]
        ensemble = [fit(other, s) for s in SEEDS]
        folds[path] = evaluate(held, dict(historical=ensemble))
    for group, report in result.items():
        linked = [m for r in rows if r["split"] == group for m in r["mentions"] if "native" in m]
        report["linked_mentions"] = len(linked)
        report["linked_detected"] = sum(m["predicted"]["historical"] for m in linked)
    published = [{k: v for k, v in r.items() if k != "text"} for r in rows]
    states = [m.state_dict() for m in models["historical"]]
    return dict(
        sources=dict(manual=MANUAL, cadquery=CQ, files=json.loads(PINS.read_text())),
        attribution="FreeCAD manual by Yorik van Havre and contributors, CC BY 4.0. CadQuery contributors, see HUMAN10.md. Markup removed and labels added.",
        training=dict(
            passages=len(train),
            mentions=sum(len(r["mentions"]) for r in train),
            seeds=list(SEEDS),
            parameters_per_member=sum(p.numel() for p in models["historical"][0].parameters()),
            synthetic_passages_for_comparison=len(synth),
        ),
        native_links=dict(
            Counter(r["split"] for r in rows for m in r["mentions"] if "native" in m)
        ),
        evaluation=result,
        leave_one_chapter_out=folds,
        rows=published,
    ), states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("inspect")
    p.add_argument("text")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    for action in ("fit", "verify"):
        p = sub.add_parser(action)
        p.add_argument("--manual", type=Path)
        p.add_argument("--cadquery", type=Path)
        p.add_argument(
            "--weights",
            type=Path,
            default=WEIGHTS if action == "verify" else None,
            required=action == "fit",
        )
        p.add_argument(
            "--output",
            type=Path,
            default=OUT if action == "verify" else None,
            required=action == "fit",
        )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "inspect":
        print(json.dumps(inspect(args.text, args.weights), indent=2))
        return
    report, states = run(list(records(args.manual, args.cadquery)))
    if args.action == "fit":
        require(
            not args.weights.exists()
            and not args.output.exists()
            and args.weights.resolve() != args.output.resolve(),
            "Use fresh output files",
        )
        for p in (args.weights, args.output):
            p.parent.mkdir(parents=True, exist_ok=True)
        with args.weights.open("xb") as f:
            torch.save(states, f)
    report["weights_sha256"] = sha256(args.weights.read_bytes()).hexdigest()
    if args.action == "verify":
        torch.testing.assert_close(
            states, torch.load(args.weights, map_location="cpu", weights_only=True)
        )
        require(
            report == json.loads(args.output.read_text()),
            "Different historical dimension experiment",
        )
    else:
        with args.output.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k in ("training", "native_links", "evaluation")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
