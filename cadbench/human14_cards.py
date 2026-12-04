"""Generate offline paired descriptions of public editable geometry."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from . import affine, human7_intake as keys, scaling11, wording7
from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "formacad.private.paired.v1"
FLAGS = ("human_authored", "rights_confirmed", "consent_local_use")
MODES = ("natural", "reordered")
SCOPE = {
    "train": "private local training and evaluation",
    "test": "private local evaluation only. My responses may never be used for training",
}
GUIDE = """FormaCAD Gen-14 · Collection instructions

Keep the two folders separate. Assign each writer an anonymous code and one split
for the entire study. Send that writer only their assigned HTML file. Do not send
model outputs or sample phrasing. Agree privately how long files will be kept
and how the writer can contact you. Never publish responses or private weights.

The card works offline in a current browser. The writer describes the pictured
design, then rephrases it with a different dimension order. The second request
is a paired measurement from the same writer, not an independent sample.
Participation and sharing the downloaded JSONL are voluntary. Nothing is uploaded.

Keep original files unchanged and private. Annotate only training submissions.
See HUMAN14.md in FormaCAD for verification, private training and scoring.
"""


def cards():
    names = dict(H="hole", W="rectangle", B="boss", P="pocket")
    for split, orders in [
        ("train", ["BHPW", "WHBBP", "HWPBHP", "PWBHHPW", "WHPBHBWP"]),
        ("test", ["WPBH", "HWPBH", "BWPPWH", "HPPWBWH", "PWWBHHBP"]),
    ]:
        for order in orders:
            n = len(order)
            last = {}
            layout = []
            for i, c in enumerate(order, 1):
                x = (2 * i - 1 - n) * 20
                y = 13 if i == 1 else 6 + i
                if split == "test":
                    y = 19 if i == 1 else f"-f{i - 1}_y"
                elif i % 2 == 0:
                    y = f"f{i - 1}_y"
                sizes = dict(
                    H=[8 + i], W=[20 + i, 9 + i], B=[16 + i, 4 + i % 4], P=[17 + i, 3 + i % 5]
                )[c]
                if c in last:
                    sizes[0] = f"f{last[c]}_" + ("length" if c == "W" else "diameter")
                last[c] = i
                layout.append((names[c], x, y, *sizes))
            q = wording7.reference(layout)
            q["parameters"].update(width=40 * n + 14, depth=84 + n, thickness=11 + n % 4)
            yield dict(layout=f"{split}-{n}", split=split, request=q)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def identity(card):
    return digest(
        dict(
            schema=SCHEMA,
            card=card,
            scope=SCOPE[card["split"]],
            template_hash=hashlib.sha256(template().encode()).hexdigest(),
        )
    )


def template():
    return (ROOT / "scripts/human14.html").read_text(encoding="utf8")


def render(card):
    q = card["request"]
    p = affine.expand_parameters(q)
    w, h = p["width"], p["depth"]

    def label(key):
        link = q["relations"].get(key)
        if not link:
            return str(p[key])
        source, field = link["source"].split("_", 1)
        sign = "−" if link["scale"] < 0 else ""
        return f"{p[key]} <b>↔ {sign}{source.upper()} {field}</b>"

    shapes = [
        f'<rect x="{-w / 2}" y="{-h / 2}" width="{w}" height="{h}" fill="#dce8ed"/>',
        f'<path d="M {-w / 2} 0 H {w / 2} M 0 {-h / 2} V {h / 2}" stroke="#486574" stroke-width=".35" stroke-dasharray="2 2"/>',
    ]
    rows = []
    for i, f in enumerate(q["features"], 1):
        x, y = p[f["x"]], -p[f["y"]]
        kind = f["kind"]
        if kind == "rectangle":
            a, b = p[f["length"]], p[f["width"]]
            shape = (
                f'<rect x="{x - a / 2}" y="{y - b / 2}" width="{a}" height="{b}" fill="#1d344b"/>'
            )
            sizes = f"X length {label(f['length'])}, Y width {label(f['width'])}"
            name = "Through window"
        else:
            color = dict(hole="#1d344b", boss="#00745e", pocket="#93491a")[kind]
            shape = f'<circle cx="{x}" cy="{y}" r="{p[f["diameter"]] / 2}" fill="{color}"/>'
            sizes = f"Diameter {label(f['diameter'])}"
            name = dict(hole="Through hole", boss="Raised boss", pocket="Blind pocket")[kind]
            if kind == "boss":
                sizes += f", height {label(f['height'])}"
            if kind == "pocket":
                sizes += f", depth {label(f['recess'])}"
        shapes.extend(
            [
                shape,
                f'<text x="{x}" y="{y + 1.7}" text-anchor="middle" font-size="5" fill="white">{i}</text>',
            ]
        )
        rows.append(
            f"<tr><th>F{i}</th><td>{name}</td><td>{label(f['x'])}</td><td>{label(f['y'])}</td><td>{sizes}</td></tr>"
        )
    payload = dict(
        schema=SCHEMA, layout=card["layout"], split=card["split"], design_sha256=identity(card)
    )
    page = template()
    for key, value in dict(
        scope=SCOPE[card["split"]],
        width=w,
        depth=h,
        thickness=p["thickness"],
        view=f"{-w / 2} {-h / 2} {w} {h}",
        shapes="".join(shapes),
        rows="".join(rows),
        payload=json.dumps(payload),
    ).items():
        page = page.replace("{{" + key + "}}", str(value))
    require("{{" not in page, "Unfilled card field")
    return page


def files():
    yield "START.txt", GUIDE.encode()
    for c in cards():
        yield c["split"] + "/" + c["layout"] + ".html", render(c).encode()


def kit(path):
    if path.suffix == ".zip":
        with ZipFile(path, "x") as archive:
            for name, content in files():
                archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    else:
        path.mkdir(parents=True, exist_ok=False)
        for name, content in files():
            target = path / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(content)


def audit():
    from . import human14_intake

    public, training = human14_intake.corpora()
    graphs = {keys.graph_key(r["request"]) for r in [*public, *training] if r.get("request")}
    orders = {keys.order(r["request"]) for r in training}
    seen = set()
    rows = []
    for c in cards():
        q = c["request"]
        graph, order = keys.graph_key(q), keys.order(q)
        require(graph not in graphs and order not in seen, "Repeated graph or collection order")
        graphs.add(graph)
        seen.add(order)
        rows.append(
            dict(
                layout=c["layout"],
                design_sha256=identity(c),
                html_sha256=hashlib.sha256(render(c).encode()).hexdigest(),
                features=len(order),
                links=len(q["relations"]),
                order_in_synthetic_training=order in orders,
                edit_mm=scaling11.geometry(c),
                original_and_edited_verified=True,
            )
        )
    return dict(
        scope="Blank forms with synthetic geometry. No participant performance is measured.",
        synthetic_rows=len(training),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("audit")
    sub.add_parser("kit").add_argument("path", type=Path)
    args = p.parse_args()
    if args.action == "kit":
        kit(args.path)
    else:
        print(json.dumps(audit(), indent=2))
