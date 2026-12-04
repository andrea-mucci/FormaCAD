"""Fixed long layouts for voluntary private description collection."""

import hashlib
import json
from pathlib import Path

from . import wording7
from .hybrid_native import require

TEMPLATE = Path(__file__).resolve().parents[1] / "scripts/human12.html"
SCHEMA = "formacad.private.long.v1"
FLAGS = ("human_authored", "rights_confirmed", "consent_local_use")


def cards():
    # Each pair shares a feature count but differs in order, dimensions and links.
    # The synthetic geometry is public. Only the participant supplies the wording.
    names = dict(H="hole", W="rectangle", P="pocket", B="boss")
    for split, orders in [
        ("train", ["HWBP", "BPHWB", "WPBHWP", "PHWBPHW", "HWBPHWBP"]),
        ("test", ["PBWH", "WHBPW", "HBWPHB", "BWHPPWB", "PHBWWBHP"]),
    ]:
        for order in orders:
            n = len(order)
            layout = []
            last = {}
            for i, char in enumerate(order, 1):
                x = (2 * i - 1 - n) * (21 if split == "train" else 23)
                y = (i * 7 + n) % 19 - 9
                if i > 1 and i % 2 == (split == "train"):
                    y = ("-" if i % 3 else "") + f"f{i - 1}_y"
                sizes = dict(
                    H=[9 + i], W=[21 + i, 11 + i], P=[18 + i, 3 + i % 4], B=[17 + i, 4 + i % 5]
                )[char]
                if char in last:
                    sizes[0] = f"f{last[char]}_" + ("length" if char == "W" else "diameter")
                last[char] = i
                layout.append((names[char], x, y, *sizes))
            req = wording7.reference(layout)
            req["parameters"].update(
                width=2 * layout[-1][1] + 58, depth=91 + n, thickness=12 + n % 3
            )
            yield dict(layout=f"{split}-{n}", split=split, request=req)


def identity(card):
    return hashlib.sha256(json.dumps(card, sort_keys=True).encode()).hexdigest()


def render(card):
    from . import search4

    request = card["request"]
    search4.solid(request)
    p = request["parameters"]
    links = request.get("relations", {})
    w, h = p["width"], p["depth"]

    def val(key):
        if key in p:
            return p[key]
        ref = links[key]
        return ref["scale"] * val(ref["source"])

    def label(key):
        if key in p:
            return str(p[key])
        ref = links[key]
        source, role = ref["source"].split("_")
        return f"{val(key)} (tracks {'−' if ref['scale'] < 0 else ''}{source.upper()} {role})"

    shapes = []
    lines = []
    for i, f in enumerate(request["features"], 1):
        x, y = val(f["x"]), -val(f["y"])
        kind = f["kind"]
        if kind == "rectangle":
            a, b = val(f["length"]), val(f["width"])
            shapes.append(
                f'<rect x="{x - a / 2}" y="{y - b / 2}" width="{a}" height="{b}" fill="#203842"/>'
            )
            sizes = f"Length {label(f['length'])}, width {label(f['width'])}"
        else:
            color = dict(hole="#203842", boss="#098575", pocket="#a4510d")[kind]
            shapes.append(
                f'<circle cx="{x}" cy="{y}" r="{val(f["diameter"]) / 2}" fill="{color}"/>'
            )
            sizes = f"Diameter {label(f['diameter'])}"
            if kind == "boss":
                sizes += f", height {label(f['height'])}"
            if kind == "pocket":
                sizes += f", depth {label(f['recess'])}"
        shapes.append(
            f'<text x="{x}" y="{y}" dy="0.33em" font-size="6" fill="white" text-anchor="middle">{i}</text>'
        )
        name = dict(
            rectangle="Through window", hole="Through hole", boss="Boss", pocket="Round pocket"
        )[kind]
        lines.append(
            f"<tr><td>F{i}</td><td>{name}</td><td>{label(f['x'])}</td><td>{label(f['y'])}</td><td>{sizes}</td></tr>"
        )
    payload = {k: card[k] for k in ("split", "layout")} | dict(
        schema=SCHEMA, design_sha256=identity(card)
    )
    scope = (
        "private training and evaluation"
        if card["split"] == "train"
        else "private evaluation only, with no training"
    )
    drawing = f'<svg aria-label="Top view" role="img" viewBox="{-w / 2} {-h / 2} {w} {h}">{"".join(shapes)}</svg>'
    title = f"{w} × {h} × {p['thickness']} mm"
    page = TEMPLATE.read_text()
    for k, v in dict(
        scope=scope, title=title, drawing=drawing, rows="".join(lines), payload=json.dumps(payload)
    ).items():
        require("{{" + k + "}}" in page, "Missing template slot")
        page = page.replace("{{" + k + "}}", v)
    return page
