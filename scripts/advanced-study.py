"""Build an offline description study or privately score voluntary submissions."""

import argparse
import hashlib
import math
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.design import build, compare_shapes  # noqa: E402
from cadbench.fixtures import write_json, write_rows  # noqa: E402
from cadbench.unified_geometry import compile_graph, oracle, _instances  # noqa: E402

BASE = Path(__file__).with_name("feature-study.py")
validate = runpy.run_path(str(BASE))["validate"]


def feature(
    kind,
    x="x",
    y="y",
    diameter="diameter",
    x_from="center",
    y_from="center",
    mirror="none",
    **sizes,
):
    return dict(
        kind=kind, x=x, y=y, diameter=diameter, x_from=x_from, y_from=y_from, mirror=mirror, **sizes
    )


def tasks():
    def part(p, features, *edits):
        r = dict(parameters=p, features=features, edits=list(edits))
        compile_graph(r)
        if len(set(p.values())) != len(p):
            raise ValueError("Study values must uniquely identify parameters")
        return r

    return dict(
        slope=part(
            dict(width=127, depth=83, thickness=13, x=-18, y=11, diameter=7, angle=19),
            [feature("tilted_x", angle="angle")],
            dict(angle=34),
            dict(thickness=17),
        ),
        reflection=part(
            dict(width=146, depth=91, thickness=14, x=27, y=21, diameter=8, angle=-23),
            [feature("tilted_y", angle="angle", x_from="left", y_from="bottom", mirror="x")],
            dict(angle=-36),
            dict(width=160),
        ),
        passage=part(
            dict(width=119, depth=76, thickness=9, x=29, y=-12, diameter=24, height=8, bore=7),
            [feature("bored_boss", x_from="right", height="height", bore="bore")],
            dict(height=16),
            dict(width=137),
        ),
        floor=part(
            dict(
                width=132,
                depth=87,
                thickness=15,
                x=-24,
                y=28,
                diameter=26,
                height=9,
                bore=8,
                recess=14,
            ),
            [feature("recessed_boss", y_from="top", height="height", bore="bore", recess="recess")],
            dict(height=18),
            dict(recess=19),
            dict(depth=99),
        ),
        linkage=part(
            dict(
                width=156,
                depth=88,
                thickness=17,
                x=-38,
                y=12,
                diameter=25,
                height=9,
                bore=6,
                u=33,
                v=-11,
                outer=21,
                rise=7,
                recess=13,
            ),
            [
                feature("bored_boss", height="height", bore="bore"),
                feature(
                    "recessed_boss",
                    x="u",
                    y="v",
                    diameter="outer",
                    height="rise",
                    bore="bore",
                    recess="recess",
                ),
            ],
            dict(bore=11),
            dict(rise=15),
        ),
    )


def plan(r):
    p = r["parameters"]
    w, d = p["width"], p["depth"]
    s = 260 / w
    svg = f'<svg viewBox="-150 -118 300 236" role="img" aria-label="Top view with horizontal X and vertical Y axes"><rect x="-130" y="{-s * d / 2}" width="260" height="{s * d}" fill="#cfe1e9"/><path d="M-136 0H136M0 -108V108" stroke="#65818c" stroke-dasharray="4 3"/><text x="126" y="-6" fill="#ef7137">+X</text><text x="4" y="-96" fill="white">+Y</text>'
    for i, (kind, x, y, a) in enumerate(_instances(r, p)):
        x, y = x * s, -y * s
        radius = s * a["diameter"] / 2
        if "angle" in a:
            angle = math.radians(a["angle"])
            shift = s * p["thickness"] * math.tan(angle)
            about_x = kind == "tilted_x"
            u, v = (x, y - shift) if about_x else (x - shift, y)
            rx, ry = (
                (radius, radius / math.cos(angle))
                if about_x
                else (radius / math.cos(angle), radius)
            )
            svg += f'<ellipse cx="{x}" cy="{y}" rx="{rx}" ry="{ry}" fill="#142d3e"/><ellipse cx="{u}" cy="{v}" rx="{rx}" ry="{ry}" fill="none" stroke="#bd4518" stroke-width="2" stroke-dasharray="3 2"/><path d="M{x} {y}L{u} {v}" stroke="#ef7137" stroke-width="2"/>'
        else:
            color = "#e6ae4f" if "recess" in a else "#142d3e"
            svg += f'<circle cx="{x}" cy="{y}" r="{radius}" fill="#07816d"/><circle cx="{x}" cy="{y}" r="{s * a["bore"] / 2}" fill="{color}"/>'
        letter = chr(65 + i) if len(r["features"]) > 1 else ("copy" if i else "A")
        svg += f'<text x="{x}" y="{y - radius - 7}" text-anchor="middle" fill="#142d3e" font-weight="bold">{letter}</text>'
    return svg + "</svg>"


def section(f, p):
    t = p["thickness"]
    if "angle" in f:
        a = math.radians(p[f["angle"]])
        u = t * math.tan(a) * (1 if f["kind"] == "tilted_x" else -1)
        radius = p[f["diameter"]] / (2 * math.cos(a))
        return f'<rect x="-34" y="0" width="68" height="{t}" fill="#cfe1e9"/><path d="M{-radius} 0H{radius}L{u + radius} {t}H{u - radius}Z" fill="#142d3e"/><path d="M0 0L{u} {t}" stroke="#fd8652" stroke-width=".7"/>'
    d, h, b = [p[f[k]] for k in ("diameter", "height", "bore")]
    depth = p[f["recess"]] if "recess" in f else t + h
    color = "#e6ae4f" if "recess" in f else "#142d3e"
    return f'<rect x="-34" y="0" width="68" height="{t}" fill="#cfe1e9"/><rect x="{-d / 2}" y="{-h}" width="{d}" height="{h}" fill="#07816d"/><rect x="{-b / 2}" y="{-h}" width="{b}" height="{depth}" fill="{color}"/>'


def card(index, key, r):
    p = r["parameters"]
    names = dict(
        slope="A steeper angle",
        reflection="A steeper angle",
        passage="A taller boss",
        floor="A taller boss",
        linkage="A wider shared bore",
    )
    specs = f"<p>Plate · width {p['width']} · depth {p['depth']} · thickness {p['thickness']}</p>"
    sections = ""
    for i, f in enumerate(r["features"]):
        letter = chr(65 + i)
        coords = " · ".join(
            f"{axis.upper()} {p[f[axis]]} from {f[axis + '_from']}" for axis in "xy"
        )
        if "angle" in f:
            axis = f["kind"][-1].upper()
            side = "+Y" if axis == "X" else "+X"
            dims = f"Through · diameter {p[f['diameter']]} · rotation about {axis} {p[f['angle']]:+}° from downward vertical"
            if f["mirror"] == "x":
                dims += " · left–right reflection including the direction"
        else:
            side = "+X"
            bore = p[f["bore"]] if not i else "linked to A"
            depth = (
                "through boss and plate"
                if "recess" not in f
                else f"blind · depth {p[f['recess']]} below boss top"
            )
            dims = f"Boss · outside diameter {p[f['diameter']]} · height {p[f['height']]} · concentric bore diameter {bore} · {depth}"
        specs += f"<p><b>{letter}</b> · {coords}<br>{dims}</p>"
        sections += f'<p>{letter} section · {side} to the right</p><svg viewBox="0 0 152 56" role="img" aria-label="{letter} section before and after"><g transform="translate(37 26)">{section(f, p)}</g><g transform="translate(115 26)">{section(f, p | r["edits"][0])}</g><text x="37" y="51" text-anchor="middle" font-size="6" fill="white">Original</text><text x="115" y="51" text-anchor="middle" font-size="6" fill="white">After edit</text></svg>'
    return f'<article><div>{plan(r)}{sections}</div><div><h2>Part {index}</h2>{specs}<p>Illustrated edit · {names[key]}</p><label>Your request<textarea data-id="{key}" maxlength="3000"></textarea></label></div></article>'


def render(path):
    targets = tasks()
    base = BASE.with_suffix(".html").read_text()
    header = (
        base[: base.index("<h1>How")]
        .replace("eight editable", "five editable")
        .replace("36% 1fr", "43% 1fr")
    )
    footer = (
        base[base.index("<footer>") :]
        .replace("of eight answered", "of five answered")
        .replace("'features-'", "'advanced-'")
    )
    intro = """<h1>How would you ask for these parts?</h1>
<p>Describe any of the five original designs in English, in your own words, without AI or another writer. Include each independent measurement once with its unit. Explain what stays linked as dimensions change. The edited drawings illustrate relationships. Only describe the original sizes.</p>
<p>Lengths are in millimetres. Angles are signed degrees, using the right-hand rule about the marked axis. The top views use centered coordinates unless an edge is named. Orange dashed outlines show exits underneath. Dark areas are through openings, green areas are raised and gold areas are blind cavities. Each section shows a local slice before and after an illustrative edit.</p>
<p>Leave out personal or confidential information. Nothing is sent automatically. Drafts disappear on reload. Download and inspect the file before deciding whether to share it privately with the project owner.</p>"""
    path.write_text(
        header
        + intro
        + "".join(card(i, k, r) for i, (k, r) in enumerate(targets.items(), 1))
        + footer
    )


def dimensions(r):
    angles = {f["angle"] for f in r["features"] if "angle" in f}
    return {k: ("degrees" if k in angles else "mm", v) for k, v in r["parameters"].items()}


def compare(target, pred):
    source = dimensions(target)
    actual = dimensions(pred)
    inverse = {v: k for k, v in actual.items()}
    if len(inverse) != len(actual) or set(source.values()) != set(inverse):
        raise ValueError("Independent values or units differ")
    edits = [{inverse[source[k]]: v for k, v in patch.items()} for patch in target["edits"]]
    graph = compile_graph(pred)
    checks = []
    for expected, patch in zip([{}, *target["edits"]], [{}, *edits], strict=True):
        ref = oracle(target, expected)
        try:
            checks.append(compare_shapes(ref, build(graph, patch or None)[0])["ok"])
        except (RuntimeError, ValueError, ArithmeticError):
            checks.append(False)
    return dict(nominal=checks[0], edited=all(checks[1:]), states=checks)


def assess(model, targets, answer):
    rec = dict(
        author=answer["author_id"],
        id=answer["id"],
        nominal=False,
        edited=False,
        clarification=False,
        refused=False,
    )
    try:
        proposal = model.inspect(answer["prompt"])
    except (RuntimeError, ValueError, ArithmeticError):
        rec.update(refused=True, error="No interpretation")
        return rec
    rec["clarification"] = bool(proposal.get("questions"))
    try:
        rec.update(compare(targets[answer["id"]], proposal["request"]))
    except ValueError:
        rec["error"] = "Incompatible dimensions or invalid geometry"
    return rec


def score(files, out):
    from cadbench import general

    targets = tasks()
    answers = list(validate(files, targets))
    if not answers:
        raise ValueError("No voluntary replies")
    model = general.load()
    records = [assess(model, targets, a) for a in answers]
    authors = len({r["author"] for r in records})
    report = dict(
        scope="Voluntary self-attested descriptions. Refusals count as misses. Only aggregates may be shared.",
        checkpoint_sha256=hashlib.sha256(general.WEIGHTS.read_bytes()).hexdigest(),
        authors=authors,
        submitted=len(records),
        unanswered=authors * len(targets) - len(records),
        refused=sum(r["refused"] for r in records),
        clarification=sum(r["clarification"] for r in records),
        nominal=sum(r["nominal"] for r in records),
        all_states=sum(r["nominal"] and r["edited"] for r in records),
    )
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    write_json(out / "summary.json", report)
    write_rows(out / "private.jsonl", records)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", nargs="*", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.answers:
        score(args.answers, args.output)
    else:
        render(args.output)
