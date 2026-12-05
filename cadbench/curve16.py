"""Editable tangent arch support. Deterministic bounded language and analytic checks."""

import argparse
from html import escape
import inspect
import json
import math
from pathlib import Path
import re
import subprocess

from . import affine, design
from .fixtures import write_json
from .hybrid_native import require, ROOT

EXAMPLE = (
    "Arch support, span 48 mm, rise 40 mm, wall 4 mm, width 16 mm, foot 18 mm, base 5 mm, bore 6 mm"
)
NAMES = {
    "radius": ("radius", "inside radius", "shoulder radius", "bend radius"),
    "span": ("span", "clear span", "inside span", "opening width"),
    "rise": ("rise", "clear rise", "inside height", "clear height"),
    "wall": ("wall", "wall thickness", "rib thickness"),
    "width": ("width", "band width", "rib width"),
    "foot": ("foot", "foot extension", "flange extension"),
    "base": ("base", "base thickness", "foot thickness"),
    "bore": ("bore", "bore diameter", "hole diameter", "mounting hole diameter"),
}
LABELS = {s: k for k, words in NAMES.items() for s in words}
START = re.compile(
    r"^\s*(?:(?:make|design|build|create)\s+)?(?:an?\s+)?(?:arched|arch|curved)\s+(?:support|bracket)(?=$|[\s,:;])",
    re.I,
)


def eligible(text):
    return isinstance(text, str) and bool(START.match(text))


def predict(text):
    require(
        eligible(text) and len(text) <= 1200, "Specify an arch support and seven labelled lengths."
    )
    rest = START.sub("", text, count=1).lower().strip(" ,:;\n\t").removesuffix(".")
    rest = re.sub(r"^with\s+", "", rest)
    p = {}
    for part in re.split(r"[,;\n]+|\s+and\s+", rest):
        clause = " ".join(part.strip().removeprefix("*").strip().split())
        m = re.fullmatch(
            r"([a-z ]+?)(?:\s*[:=]\s*| (?:of |is )?)(\d+(?:\.\d+)?|\.\d+)\s*(mm|cm|in|inches)",
            clause,
        )
        require(
            m and m[1] in LABELS,
            "Use a named arch dimension and explicit mm, cm or inches in each clause.",
        )
        key = LABELS[m[1]]
        require(key not in p, f"Specify {key} once.")
        p[key] = float(m[2]) * {"mm": 1, "cm": 10, "in": 25.4, "inches": 25.4}[m[3]]
    q = dict(kind="arch_support", parameters=p, edits=[])
    states(q)
    return q


def guard(p):
    if any(not 0.1 <= v <= 1000 for v in p.values()):
        raise ValueError("Use dimensions between 0.1 and 1000 mm.")
    radius = p.get("radius", p["span"] / 2)
    if "radius" in p and p["span"] - 2 * radius < 0.1:
        raise ValueError(
            "Leave a straight bridge of at least 0.1 mm or omit radius for a semicircle."
        )
    if p["rise"] - radius - p["base"] < 0.1:
        raise ValueError("Keep the arc spring at least 0.1 mm above the top of the foot.")
    if min(p["foot"], p["width"]) - p["bore"] < 0.2:
        raise ValueError("Keep at least 0.1 mm of material around each mounting bore.")


def states(q):
    require(
        isinstance(q, dict)
        and q.get("kind") == "arch_support"
        and "parameters" in q
        and q.keys() <= {"kind", "parameters", "relations", "edits"},
        "Expected an arch support request.",
    )
    edits = q.get("edits", [])
    require(
        isinstance(edits, list)
        and len(edits) <= 64
        and all(isinstance(e, dict) and e for e in edits),
        "Supply up to 64 nonempty parameter edits.",
    )
    result = []
    for edit in [{}, *edits]:
        p, _ = affine.plan(q, edit)
        require(
            p.keys() in (NAMES.keys(), NAMES.keys() - {"radius"}),
            "Specify span, rise, wall, width, foot, base and bore. Radius is optional.",
        )
        guard(p)
        result.append(p)
    return result


def build(p):
    """Extrude the tangent XZ boundary and drill both mounting feet."""
    import cadquery as cq

    guard(p)
    half = p["span"] / 2
    r = p.get("radius", half)
    flat = half - r
    outer = half + p["wall"]
    edge = outer + p["foot"]
    z = p["rise"] - r
    b, w = p["base"], p["width"]

    def crown(path, radius, direction):
        if not flat:
            return path.threePointArc((0, z + radius), (direction * radius, z))
        # Each quarter arc is tangent to a leg and to the flat crown.
        a = radius / (2**0.5)
        end = direction * flat
        return (
            path.threePointArc((-end - direction * a, z + a), (-end, z + radius))
            .lineTo(end, z + radius)
            .threePointArc((end + direction * a, z + a), (end + direction * radius, z))
        )

    path = (
        cq.Workplane("XZ", origin=(0, w / 2, 0)).moveTo(-edge, 0).lineTo(-half, 0).lineTo(-half, z)
    )
    path = (
        crown(path, r, 1)
        .lineTo(half, 0)
        .lineTo(edge, 0)
        .lineTo(edge, b)
        .lineTo(outer, b)
        .lineTo(outer, z)
    )
    arch = crown(path, r + p["wall"], -1).lineTo(-outer, b).lineTo(-edge, b).close().extrude(w)
    x = outer + p["foot"] / 2
    tools = (
        cq.Workplane("XY", origin=(0, 0, -1))
        .pushPoints([(-x, 0), (x, 0)])
        .circle(p["bore"] / 2)
        .extrude(b + 2)
    )
    return arch.cut(tools).val()


def verify(p, shape):
    from .geometry import _cylinders, _near

    m = design.metrics(shape)
    half = p["span"] / 2
    r = p.get("radius", half)
    flat = half - r
    t, w, b, f, d = (p[k] for k in ("wall", "width", "base", "foot", "bore"))
    z = p["rise"] - r
    edge = half + t + f
    x = half + t + f / 2
    expected = (
        w * (math.pi * t * (2 * r + t) / 2 + 2 * t * (z + flat) + 2 * b * f)
        - 2 * math.pi * (d / 2) ** 2 * b
    )
    require(math.isclose(m["volume_mm3"], expected, rel_tol=1e-7), "Analytic arch volume mismatch.")
    require(
        _near(m["bounds_mm"], [-edge, -w / 2, 0, edge, w / 2, p["rise"] + t]),
        "Arch extents changed.",
    )
    axes = _cylinders(shape, spatial=True)
    wanted = [[cx, 0, z, 0, 0, 0, 0, 1, 0, 0, 0, 0, a] for cx in {-flat, flat} for a in (r, r + t)]
    wanted.extend([[a, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, d / 2] for a in (-x, x)])
    require(
        len(axes) == len(wanted) and all(any(_near(a, v) for a in axes) for v in wanted),
        "The crown or mounting bore axes and radii changed.",
    )
    return m | dict(
        inner_radius_mm=r, bridge_mm=2 * flat, spring_height_mm=z, mounting_pitch_mm=2 * x
    )


def validate(request):
    metrics = [verify(p, build(p)) for p in states(request)]
    return metrics[0] | dict(ok=True, edited=metrics[1:])


def source(q):
    states(q)
    # Only validated numeric literals and fixed field names enter the standalone file.
    _, ordered = affine.plan(q)
    lines = [
        inspect.getsource(guard),
        inspect.getsource(build),
        "def make(parameters):",
        "    p = dict(parameters)",
        f"    if p.keys() != set({sorted(q['parameters'])!r}):",
        "        raise ValueError('Edit only independent parameters.')",
    ]
    for k, link in ordered.items():
        terms = [repr(link["offset"])]
        terms.extend(f"({t['scale']!r} * p[{t['source']!r}])" for t in affine.terms(link))
        lines.append(f"    p[{k!r}] = " + " + ".join(terms))
    return "\n".join(
        lines
        + [
            "    return build(p)",
            "",
            "# Change independent dimensions in millimeters and rerun.",
            f"p = {q['parameters']!r}",
            "result = make(p)",
            "if 'show_object' in globals():",
            "    show_object(result)",
            "",
        ]
    )


def export(request, out):
    from .phase1 import read_shape

    values = states(request)
    targets = [build(p) for p in values]
    for p, s in zip(values, targets, strict=True):
        verify(p, s)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "request.json", request)
    (out / "part.py").write_text(source(request))
    _, links = affine.plan(request)
    write_json(
        out / "native-input.json",
        dict(parameters=request["parameters"], links=links, states=values),
    )
    with (out / "native.log").open("wb") as log:
        run = subprocess.run(
            [ROOT / "scripts/freecad-python", Path(__file__).with_name("curve16_fc.py"), out],
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=240,
        )
    require(
        run.returncode == 0 and (out / "native.json").exists(),
        "FreeCAD export failed. See native.log.",
    )
    result = json.loads((out / "native.json").read_text())
    checks = []
    for i, (p, s, edit) in enumerate(
        zip(values, targets, [{}, *request.get("edits", [])], strict=True)
    ):
        name = "part.step" if i == 0 else f"edit-{i - 1}.step"
        actual = read_shape(out / name)
        metrics = verify(p, actual)
        match = design.compare_shapes(s, actual)
        require(match["ok"], f"Reopened FreeCAD geometry disagrees with the arc profile in {name}.")
        checks.append(
            dict(step=name, edit=edit, relative_difference=match["relative_difference"], **metrics)
        )
    result.update(ok=True, checks=checks)
    write_json(out / "result.json", result)
    return result


def review_html(request):
    """Front and plan views at a common scale. Geometry is already validated."""
    metrics = validate(request)
    p = states(request)[0]
    r, z, x = (metrics[k] for k in ("inner_radius_mm", "spring_height_mm", "mounting_pitch_mm"))
    half = p["span"] / 2
    flat = half - r
    outer = half + p["wall"]
    ro = r + p["wall"]
    edge = outer + p["foot"]
    top = z + ro
    w, b, d = p["width"], p["base"], p["bore"]
    pad = max(edge, top, w) * 0.09
    y = 3 * pad
    bores = "".join(
        f'<circle cx="{a}" cy="{y + w / 2}" r="{d / 2}" fill="white"/>' for a in (-x / 2, x / 2)
    )
    annotations = []
    for k in NAMES:
        if k not in p:
            continue
        link = request.get("relations", {}).get(k)
        note = "Independent"
        if link:
            note = " + ".join(f"{t['scale']:g} × {t['source']}" for t in affine.terms(link))
            if link["offset"]:
                note += f" {link['offset']:+g} mm"
        annotations.append(f"<tr><td>{k}</td><td>{p[k]:g}</td><td>{escape(note)}</td></tr>")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Arch support review</title>
<style>body{{font:16px/1.55 system-ui;color:#183143;max-width:760px;margin:3rem auto;padding:0 1rem}}
svg{{display:block;width:100%;max-height:490px;background:#f1f6f6;border-radius:12px}}
table{{width:100%;border-collapse:collapse;text-align:left}}td,th{{padding:.5rem;border-bottom:1px solid #ccdada}}
small{{color:#11695f;letter-spacing:.1em}}</style></head><body>
<small>FORMACAD / CURVED SUPPORT</small><h1>Review the arch and mounting feet</h1>
<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Front elevation above the plan with two mounting holes"
 viewBox="{-edge - pad} {-top - pad} {2 * (edge + pad)} {top + y + w + 2 * pad}">
<g stroke="#104c53" stroke-width="{pad / 10}" fill="#95d6c6">
<path d="M {-edge} 0 H {-half} V {-z} A {r} {r} 0 0 1 {-flat} {-z - r} H {flat} A {r} {r} 0 0 1 {half} {-z} V 0 H {edge} V {-b} H {outer} V {-z}
 A {ro} {ro} 0 0 0 {flat} {-top} H {-flat} A {ro} {ro} 0 0 0 {-outer} {-z} V {-b} H {-edge} Z"/>
<rect x="{-edge}" y="{y}" width="{2 * edge}" height="{w}"/>
<rect x="{-outer}" y="{y}" width="{2 * outer}" height="{w}" fill="#397d85"/>{bores}</g></svg>
<p>Front elevation above plan. The inner radius is {r:g} mm. The legs meet the crown at Z = {z:g} mm.
Mounting centers are {x:g} mm apart. Solid volume is {metrics["volume_mm3"] / 1000:.3f} cm³.</p>
<table><thead><tr><th>Parameter</th><th>mm</th><th>Edit behavior</th></tr></thead>
<tbody>{"".join(annotations)}</tbody></table>
<p>Span is the clear opening. Rise runs from the mounting plane to the inside crown.
Foot measures outward from each leg. Width runs front to back. Check fit and loading separately.</p>
</body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompt")
    ap.add_argument(
        "--edit",
        action="append",
        default=[],
        metavar="NAME=MM",
        help="One independent edit trial per flag",
    )
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    request = predict(args.prompt)
    for text in args.edit:
        key, number = text.split("=", 1)
        request["edits"].append({key: float(number)})
    result = export(request, args.output)
    (args.output / "review.html").write_text(review_html(request))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
