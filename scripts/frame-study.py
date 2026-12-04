"""Collect voluntary descriptions offline and compare both frame encoders locally."""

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


def feature(kind, x, y, diameter, **extra):
    return (
        dict(
            kind=kind, x=x, y=y, diameter=diameter, x_from="center", y_from="center", mirror="none"
        )
        | extra
    )


def dimensions(r):
    angles = {f[k] for f in r["features"] for k in ("angle", "tilt") if k in f}
    return {k: ("deg" if k in angles else "mm", v) for k, v in r["parameters"].items()}


def part(parameters, features, *edits):
    r = dict(parameters=parameters, features=features, edits=list(edits))
    compile_graph(r)
    if len(set(dimensions(r).values())) != len(parameters):
        raise ValueError("Ambiguous reference dimensions")
    return r


def tasks():
    return dict(
        rotation=part(
            dict(width=114, depth=82, thickness=18, x=-14, y=11, hole=7, ax=18, ay=-27),
            [feature("compound", "x", "y", "hole", angle="ax", tilt="ay")],
            dict(ay=25),
            dict(ax=-22),
            dict(thickness=24),
        ),
        reflected=part(
            dict(width=148, depth=98, thickness=21, x=28, y=31, hole=8, ax=-24, ay=19),
            [
                feature(
                    "compound",
                    "x",
                    "y",
                    "hole",
                    angle="ax",
                    tilt="ay",
                    x_from="left",
                    y_from="top",
                    mirror="x",
                )
            ],
            dict(thickness=34),
            dict(width=170),
            dict(ax=27),
        ),
        support=part(
            dict(
                width=163,
                depth=94,
                thickness=14,
                x=-38,
                y=12,
                d=43,
                h=11,
                u=36,
                v=-17,
                e=30,
                r=9,
                dx=7,
                dy=-4,
                hole=8,
                drop=16,
            ),
            [
                feature("boss", "x", "y", "d", height="h"),
                feature("boss", "u", "v", "e", height="r"),
                feature("boss_pocket", "dx", "dy", "hole", parent=1, recess="drop"),
            ],
            dict(x=-13),
            dict(h=18),
            dict(dx=-8),
        ),
        inherited=part(
            dict(width=158, depth=112, thickness=15, x=34, y=29, d=37, h=12, dx=-6, dy=4, hole=9),
            [
                feature("boss", "x", "y", "d", height="h", x_from="right", mirror="y"),
                feature("boss_hole", "dx", "dy", "hole", parent=1),
            ],
            dict(dy=-8),
            dict(x=47),
            dict(h=19),
        ),
    )


NOTES = dict(
    rotation="Reverse the second rotation to +25°.",
    reflected="Increase plate thickness to 34 mm.",
    support="Move the first boss to X = −13 mm. The pocket follows it.",
    inherited="Move the original cut to local Y = −8 mm. The lower copy follows by reflection.",
)


def plan(r, patch, title):
    p = r["parameters"] | patch
    w, d, t = p["width"], p["depth"], p["thickness"]
    s = 258 / w
    svg = f'<svg viewBox="-150 -116 300 232" role="img" aria-label="{title}, top view"><rect x="-129" y="{-s * d / 2}" width="258" height="{s * d}" fill="#dce9ef"/><path d="M-136 0H136M0 -99V99" stroke="#617a87" stroke-dasharray="4 3"/><text x="123" y="-7" fill="#b44316">+X</text><text x="5" y="-99" fill="white">+Y</text>'
    for kind, x, y, a in _instances(r, p):
        x, y = x * s, -y * s
        radius = s * a["diameter"] / 2
        if kind == "compound":
            ax, ay = map(math.radians, (a["angle"], a["tilt"]))
            dx, dy = -math.tan(ay), -math.tan(ax) / math.cos(ay)
            u, v = x + s * t * dx, y + s * t * dy
            major = radius * math.hypot(1, dx, dy)
            angle = math.degrees(math.atan2(dy, dx))
            for cx, cy, style in [
                (x, y, 'fill="#152f43"'),
                (u, v, 'fill="none" stroke="#b44316" stroke-width="2" stroke-dasharray="3 2"'),
            ]:
                svg += f'<ellipse cx="{cx}" cy="{cy}" rx="{major}" ry="{radius}" transform="rotate({angle} {cx} {cy})" {style}/>'
            svg += f'<path d="M{x} {y}L{u} {v}" stroke="#ee782f" stroke-width="2"/><path d="M0 0L-6 -3V3Z" fill="#ee782f" transform="translate({u} {v}) rotate({angle})"/>'
        else:
            color = dict(boss="#07816d", boss_hole="#152f43", boss_pocket="#f9b447")[kind]
            svg += f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>'
            if kind == "boss":
                svg += f'<path d="M{x - 3} {y}h6M{x} {y - 3}v6" stroke="white"/>'
    return (
        svg
        + f'<text x="0" y="108" text-anchor="middle" font-size="11" fill="white">{title}</text></svg>'
    )


def card(i, key, r):
    p = r["parameters"]
    specs = f"<p>Plate · width {p['width']} · depth {p['depth']} · thickness {p['thickness']}</p>"
    for j, f in enumerate(r["features"], 1):
        xy = " · ".join(
            f"{k.upper()} {p[f[k]]}" + ("" if "parent" in f else " from " + f[k + "_from"])
            for k in "xy"
        )
        dia = p[f["diameter"]]
        if f["kind"] == "compound":
            detail = f"Through hole Ø{dia} · top entry at {xy}<br>Fixed X rotation {p[f['angle']]:+}° followed by fixed Y rotation {p[f['tilt']]:+}°"
        elif f["kind"] == "boss":
            detail = f"Round boss Ø{dia} · height {p[f['height']]} · {xy}"
        else:
            cut = (
                f"Blind pocket Ø{dia} · depth {p[f['recess']]} from boss top"
                if "recess" in f
                else f"Hole Ø{dia} through boss and plate"
            )
            detail = (
                f"{cut}<br>Attached to feature {f['parent']} · offsets from that boss center · {xy}"
            )
        if f["mirror"] != "none":
            direction = {"x": "left to right", "y": "top to bottom"}[f["mirror"]]
            detail += f"<br>One additional copy reflected {direction}, including direction and attached features"
        specs += f"<p><b>Feature {j}</b><br>{detail}</p>"
    return f'<article><div>{plan(r, {}, "Original")}{plan(r, r["edits"][0], "After one edit")}</div><div><h2>Part {i}</h2>{specs}<p><b>Illustrated change</b><br>{NOTES[key]}</p><label>Your request for the original part<textarea data-id="{key}" maxlength="3000"></textarea></label></div></article>'


def render(path):
    base = BASE.with_suffix(".html").read_text()
    head = base[: base.index("<h1>How")].replace("eight editable", "four editable")
    footer = (
        base[base.index("<footer>") :]
        .replace("of eight answered", "of four answered")
        .replace("'features-'", "'frames-'")
    )
    intro = """<h1>How would you request these parts?</h1>
<p>Write in English, independently and without AI. Choose any of the four parts. Describe only the original design, with each independent measurement and its unit. Explain what moves together. The second view illustrates one change. Omit the changed numbers from your request.</p>
<p>All lengths are in millimetres. Each view looks down on the plate. X points right and Y up. Center coordinates start at the plate midpoint. Edge distances run inward. Rotations start from a downward direction and follow the right-hand rule about fixed axes. Orange arrows lead from dark entry openings to dashed exits underneath. Green marks raised bosses, white crosses mark their centers and gold marks a blind pocket.</p>
<p>Leave out personal and confidential details. Nothing is sent automatically. Reloading clears drafts. Review your downloaded file before deciding whether to share it privately with the project owner.</p>"""
    path.write_text(
        head
        + intro
        + "".join(card(i, k, r) for i, (k, r) in enumerate(tasks().items(), 1))
        + footer
    )


def assess(model, answer, target, refs):
    rec = dict(refused=False, clarification=False, nominal=False, all_states=False)
    try:
        a = model.inspect(answer["prompt"])
    except (ValueError, RuntimeError, ArithmeticError):
        return rec | dict(refused=True)
    rec["clarification"] = bool(a.get("questions"))
    try:
        pred = a["request"]
        source, actual = dimensions(target), dimensions(pred)
        inverse = {v: k for k, v in actual.items()}
        if len(inverse) != len(actual) or set(inverse) != set(source.values()):
            return rec | dict(reason="Independent values or units differ")
        graph = compile_graph(pred)
        edits = [{inverse[source[k]]: v for k, v in patch.items()} for patch in target["edits"]]
        states = []
        for ref, edit in zip(refs, [{}, *edits], strict=True):
            try:
                states.append(compare_shapes(ref, build(graph, edit or None)[0])["ok"])
            except (ValueError, RuntimeError, ArithmeticError):
                states.append(False)
        return rec | dict(states=states, nominal=states[0], all_states=all(states))
    except (ValueError, RuntimeError, ArithmeticError):
        return rec | dict(reason="Invalid design")


def compare(answers, targets, models):
    refs = {
        k: [oracle(targets[k], edit) for edit in [{}, *targets[k]["edits"]]]
        for k in {r["id"] for r in answers}
    }
    records = []
    for answer in answers:
        key = answer["id"]
        records.append(
            dict(
                author=answer["author_id"],
                id=key,
                **{k: assess(m, answer, targets[key], refs[key]) for k, m in models.items()},
            )
        )
    authors = len({r["author"] for r in records})
    summary = dict(
        scope="Voluntary self-attested descriptions. Only aggregates may be shared. Refusals count as misses.",
        authors=authors,
        submitted=len(records),
        unanswered=authors * len(targets) - len(records),
    )
    for k in models:
        summary[k] = {
            field: sum(r[k][field] for r in records)
            for field in ("refused", "clarification", "nominal", "all_states")
        }
    for a, b in (("cnn", "transformer"), ("transformer", "cnn")):
        summary[a + "_only"] = sum(r[a]["all_states"] and not r[b]["all_states"] for r in records)
    return summary, records


def score(files, out, checked=False):
    from cadbench import frame, axis_check

    targets = tasks()
    answers = list(validate(files, targets))
    if not answers:
        raise ValueError("No voluntary replies")
    paths = dict(cnn=frame.CONTROL, transformer=frame.WEIGHTS)
    models = {
        k: (axis_check.Checked(path) if checked else frame.load(path)) for k, path in paths.items()
    }
    if any(m.kind != k for k, m in models.items()):
        raise ValueError("Unexpected checkpoint type")
    summary, records = compare(answers, targets, models)
    summary["explicit_coordinate_check"] = checked
    summary["checkpoint_sha256"] = {
        k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in paths.items()
    }
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    write_json(out / "summary.json", summary)
    write_rows(out / "private.jsonl", records)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("answers", nargs="*", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--checked",
        action="store_true",
        help="Enable the explicit coordinate check for both encoders",
    )
    args = p.parse_args()
    if args.answers:
        score(args.answers, args.output, args.checked)
    else:
        render(args.output)
