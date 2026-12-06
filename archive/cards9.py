"""Generate offline diagram prompts with preassigned writer groups and blank consent."""

import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from random import Random
import re

from . import human7_intake as schema, human9_intake as intake, model9_train, wording7
from .affine import expand_parameters
from .design import build, compare_shapes
from .hybrid_native import require
from .unified_geometry import compile_graph

FORM = Path(__file__).resolve().parents[1] / "scripts/human7.html"
LABELS = dict(
    hole="Through hole", rectangle="Through window", pocket="Round pocket", boss="Round boss"
)
COLORS = dict(hole="#18354a", rectangle="#18354a", pocket="#ad6121", boss="#007669")
FIELDS = dict(
    x="X", y="Y", diameter="Ø", length="X size", width="Y size", height="Rise", recess="Cut depth"
)


def families(split, seed):
    """Family identity and operation order stay fixed across dimension variants."""
    require(split in ("train", "test"), "Use train or test")
    r = Random(f"cards9/{split}/{seed}")
    x = r.randint(36, 45)
    y = r.randint(5, 13)
    d = r.randint(10, 16)
    layouts = {
        "train": [
            [("hole", -x, y, d), ("rectangle", x, "f1_y", 21, 12)],
            [("boss", -x, -y, d, 5), ("hole", "-f1_x", y, "f1_diameter")],
            [
                ("rectangle", 0, -y, 16, 12),
                ("pocket", -x, y, d, 3),
                ("boss", x, "f2_y", "f2_diameter", 6),
            ],
            [("hole", x, y, d), ("boss", 0, -y, 18, 4), ("hole", "-f1_x", "-f1_y", "f1_diameter")],
        ],
        "test": [
            [("pocket", x, -y, d, 4), ("hole", -x, "f1_y", "f1_diameter")],
            [("rectangle", -x, y, 20, 13), ("boss", "-f1_x", "-f1_y", d, 5)],
            [
                ("boss", x, y, d, 6),
                ("rectangle", 0, -y, 17, 10),
                ("pocket", "-f1_x", "f2_y", "f1_diameter", 4),
            ],
            [
                ("pocket", 0, y, 18, 3),
                ("hole", -x, -y, d),
                ("hole", "-f2_x", "f1_y", "f2_diameter"),
            ],
        ],
    }
    for i, layout in enumerate(layouts[split], 1):
        req = wording7.reference(layout)
        req["parameters"].update(
            width=r.randint(151, 169), depth=r.randint(82, 96), thickness=r.randint(9, 13)
        )
        yield f"diagram9-{split}-{i}", req


def diagram(req):
    p = expand_parameters(req)
    w, h = p["width"], p["depth"]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-w / 2 - 14} {-h / 2 - 14} {w + 28} {h + 28}" role="img" aria-label="Top view. Numbered feature centres correspond to the dimension table." style="display:block;width:100%;background:#f6faf9;font:5px system-ui">',
        f'<rect x="{-w / 2}" y="{-h / 2}" width="{w}" height="{h}" fill="#dce8ea" stroke="#18354a" stroke-width=".6"/>',
        f'<path d="M {-w / 2} 0 H {w / 2 + 6} M 0 {h / 2} V {-h / 2 - 5}" stroke="#506e75" stroke-width=".35" stroke-dasharray="2 1"/>',
        f'<text x="{w / 2 + 6}" y="2">+X</text><text x="2" y="{-h / 2 - 5}">+Y</text>',
        f'<text x="0" y="{h / 2 + 8}" text-anchor="middle">{w} mm</text>',
        f'<text transform="translate({-w / 2 - 5},0) rotate(-90)" text-anchor="middle">{h} mm</text>',
    ]
    rows = []
    for i, f in enumerate(req["features"], 1):
        kind = f["kind"]
        svg.append(f'<g transform="translate({p[f["x"]]}, {-p[f["y"]]})" fill="{COLORS[kind]}">')
        if kind == "rectangle":
            a, b = p[f["length"]], p[f["width"]]
            svg.append(f'<rect x="{-a / 2}" y="{-b / 2}" width="{a}" height="{b}"/>')
        else:
            svg.append(f'<circle r="{p[f["diameter"]] / 2}"/>')
        svg.append(
            f'<text y="1.8" text-anchor="middle" fill="white" font-weight="bold">{i}</text></g>'
        )
        dims = []
        links = []
        for field, label in FIELDS.items():
            if field not in f:
                continue
            key = f[field]
            dims.append(f"{label} {p[key]:g}")
            if key in req.get("relations", {}):
                rel = req["relations"][key]
                source = rel["source"][1]
                sign = "−" if rel["scale"] < 0 else ""
                links.append(f"{label}<sub>{i}</sub> = {sign}{label}<sub>{source}</sub>")
        rows.append(
            f'<tr><th scope="row">{i} · {LABELS[kind]}</th><td>{" · ".join(dims)}</td><td>{"<br>".join(links) or "—"}</td></tr>'
        )
    return f"""<style>table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;vertical-align:top;padding:.55em;border-bottom:1px solid #b8cccf}}summary{{cursor:pointer}}.scroll{{overflow:auto}}</style>
<h2>Generated drawing · top view</h2>
<p>Rectangular plate · {w} mm wide · {h} mm deep · {p["thickness"]} mm thick. The origin is the plate centre. Positions mark feature centres. Rise and cut depth are measured from the top face.</p>
{"".join(svg)}</svg>
<div class="scroll"><table><thead><tr><th>Feature</th><th>Dimensions in mm</th><th>Live links</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p>Subscripts identify feature numbers. Each equation must stay true when the source changes. All other values are independent, even when equal. The Ø symbol denotes diameter. X size and Y size are full window dimensions. Use the numbered feature order. Describe the drawing and its edit behavior in your own words. You may mention dimensions or links later in your description.</p>"""


def render(split, writer, layout, req):
    page = FORM.read_text()

    def replace(old, new):
        nonlocal page
        require(page.count(old) == 1, "Contribution form changed")
        page = page.replace(old, new)

    replace(
        "<h1>Describe your editable part</h1>",
        "<h1>Describe this editable part</h1>" + diagram(req),
    )
    replace('id="split" required', 'id="split" disabled')
    replace(f'value="{split}"', f'value="{split}" selected')
    for field, value in (("author", writer), ("layout", layout)):
        replace(f'id="{field}" required', f'id="{field}" readonly value="{escape(value)}"')
    start = page.index("<label>Reviewed request JSON")
    stop = page.index('<label><input type="checkbox"', start)
    replace(
        page[start:stop],
        f"""<details><summary>Check the assigned editable design</summary>
<p>This graph was generated with the diagram and checked for valid geometry. Ask the collector to review it. Submit only when the graph, drawing and your description agree.</p>
<label>Assigned JSON<textarea id="request" readonly>{escape(json.dumps(req, indent=2))}</textarea></label></details>
<label><input id="checked_graph" type="checkbox" required> I checked that the assigned design matches my description.</label>""",
    )
    replace("'formacad-'+row.split+'-'+row.layout", "'formacad-'+row.author+'-'+row.layout")
    return page


def public_graphs():
    for rows in (intake.public_rows(), model9_train.public_rows()):
        for row in rows:
            if row.get("request"):
                yield schema.graph_key(row["request"])


def generate(train, test, count, seed, out):
    require(train and test and 1 <= count <= 4, "Assign both groups and choose 1 to 4 cards")
    writers = train + test
    require(
        all(re.fullmatch("[A-Za-z0-9_-]{2,40}", s) for s in writers), "Use anonymous writer codes"
    )
    require(len({s.lower() for s in writers}) == len(writers), "Assign each writer only once")
    require(not out.exists(), "Choose a fresh output folder")
    public = set(public_graphs())
    orders = set()
    assignments = []
    pages = {}
    for split, group in (("train", train), ("test", test)):
        for layout, req in list(families(split, seed))[:count]:
            order = schema.order(req)
            require(
                order not in orders and schema.graph_key(req) not in public,
                "Repeated order or public graph",
            )
            orders.add(order)
            edit, nominal, _ = intake.reference(req)
            require(compare_shapes(build(compile_graph(req))[0], nominal)["ok"], "Nominal mismatch")
            for writer in group:
                name = f"{writer}-{layout}.html"
                page = render(split, writer, layout, req)
                pages[name] = page
                assignments.append(
                    dict(
                        file=name,
                        sha256=sha256(page.encode()).hexdigest(),
                        split=split,
                        author=writer,
                        layout=layout,
                        request=req,
                        verified_edit=edit,
                    )
                )
    report = dict(
        schema="formacad.private.cards.v1",
        origin="Generated diagram assignments. No writer responses or consent are represented.",
        seed=seed,
        assignments=assignments,
    )
    out.mkdir(mode=0o700, parents=True)
    for name, page in pages.items():
        (out / name).write_text(page, encoding="utf8")
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ("train", "test"):
        parser.add_argument("--" + split, nargs="+", required=True, metavar="WRITER")
    parser.add_argument("--count", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--seed", type=int, default=901)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    report = generate(a.train, a.test, a.count, a.seed, a.output)
    print(len(report["assignments"]), "offline cards in", a.output)
