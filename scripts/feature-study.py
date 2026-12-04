"""Prepare a local description study or score voluntary replies on two geometry states."""

import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import relative, relative_plus, machining, seat  # noqa: E402
from cadbench.design import build, compare_shapes  # noqa: E402
from cadbench.fixtures import write_json, write_rows  # noqa: E402

IDS = {
    "relative": ["order0001", "order0003", "wording0020", "wording0018"],
    "seat": ["order005", "order012", "wording003", "wording006"],
}


def tasks():
    out = {}
    for kind, keys in IDS.items():
        rows = {
            r["id"]: r["request"]
            for r in map(
                json.loads, (ROOT / "results" / kind / "trials.jsonl").read_text().splitlines()
            )
        }
        for i, key in enumerate(keys):
            req = rows[key]
            p = req["parameters"]
            if len(set(p.values())) != len(p):
                raise ValueError("ambiguous measurement mapping")
            out[kind + str(i + 1)] = (kind, req)
    return out


def card(key, kind, req):
    p = req["parameters"]
    w, d = p["width"], p["depth"]
    lines = [f"Plate · width {w}, depth {d}, thickness {p['thickness']} mm"]
    if kind == "relative":
        pat = req["pattern"]
        loc = []
        for axis in ("x", "y"):
            origin = pat[axis + "_from"]
            loc.append(
                f"{axis.upper()} {p[axis]} mm from {origin} "
                + ("origin" if origin == "center" else "edge")
            )
        lines.extend(
            [
                f"Through hole · diameter {p['diameter']} mm",
                "Keep the seed center at " + ", ".join(loc) + " as the plate resizes.",
                {
                    "none": "One hole only.",
                    "x": "Add its reflection across the vertical centerline.",
                    "y": "Add its reflection across the horizontal centerline.",
                    "both": "Reflect across both centerlines to form four holes.",
                }[pat["mirror"]],
            ]
        )
        circles = [(x, y, p["diameter"], p["diameter"]) for x, y in relative.centers(req)]
    else:
        circles = []
        seen = set()
        for i, h in enumerate(req["holes"], 1):
            x, y = p[h["x"]], p[h["y"]]
            line = [f"{i}. {h['kind'].capitalize()} at X {x}, Y {y} mm"]
            for field, label in [
                ("diameter", "through diameter"),
                ("mouth", "mouth diameter"),
                ("recess", "recess depth"),
            ]:
                if field not in h:
                    line.append("90° included angle")
                elif h[field] in seen:
                    line.append(label + " linked to preceding hole")
                else:
                    line.append(f"{label} {p[h[field]]} mm")
            seen.update(h.values())
            lines.append(" · ".join(line))
            circles.append((x, y, p[h["mouth"]], p[h["diameter"]]))
    svg = f'<svg role="img" aria-label="Plate top view" viewBox="{-w / 2 - 6} {-d / 2 - 6} {w + 12} {d + 12}"><rect x="{-w / 2}" y="{-d / 2}" width="{w}" height="{d}" fill="#bde6dd"/><path d="M {-w / 2} 0 H {w / 2} M 0 {-d / 2} V {d / 2}" stroke="#669393" stroke-width=".35" stroke-dasharray="2 1"/>'
    for x, y, m, b in circles:
        svg += f'<circle cx="{x}" cy="{-y}" r="{m / 2}" fill="#e8b665"/><circle cx="{x}" cy="{-y}" r="{b / 2}" fill="#123449"/>'
    return (
        f"<article><div>{svg}</svg></div><div><h2>{key.capitalize()}</h2>"
        + "".join("<p>" + escape(s) + "</p>" for s in lines)
        + f'<label>Your description<textarea data-id="{key}" maxlength="3000"></textarea></label></div></article>'
    )


def render(path):
    cards = "".join(card(k, *v) for k, v in tasks().items())
    path.write_text(Path(__file__).with_suffix(".html").read_text().replace("<!--CARDS-->", cards))


def validate(files, targets):
    seen = set()
    for path in files:
        for row in map(json.loads, path.read_text().splitlines()):
            if (
                row.get("human_authored") is not True
                or row.get("consent_local_evaluation") is not True
            ):
                raise ValueError("human authorship and consent required")
            key = (row["author_id"], row["id"])
            if (
                not re.fullmatch("[A-Za-z0-9_-]{3,32}", key[0])
                or key[1] not in targets
                or key in seen
                or not row["prompt"].strip()
            ):
                raise ValueError("invalid alias, duplicate answer, missing text or unknown task")
            seen.add(key)
            yield row


def compare(kind, target, pred):
    compiler = relative if kind == "relative" else machining
    source = target["parameters"]
    actual = pred["parameters"]
    if sorted(source.values()) != sorted(actual.values()):
        raise ValueError("independent measurements differ")
    inverse = {v: k for k, v in actual.items()}
    rename = {k: inverse[v] for k, v in source.items()}
    patch = {rename[k]: v for k, v in target["edits"][0].items()}
    build_with = compiler
    if "features" in pred:
        from cadbench import unified_geometry

        build_with = unified_geometry
    graph = build_with.compile_graph(dict(pred, edits=[patch]))
    result = {}
    for label, a, b in [("nominal", {}, {}), ("edited", target["edits"][0], patch)]:
        result[label] = compare_shapes(compiler.oracle(target, a), build(graph, b or None)[0])["ok"]
    return result


def score(files, out, use_unified=False, use_general=False):
    targets = tasks()
    answers = list(validate(files, targets))
    if not answers:
        raise ValueError("no submissions")
    models = {
        "relative": relative_plus if relative_plus.WEIGHTS.exists() else relative,
        "seat": seat,
    }
    if use_unified or use_general:
        if use_general:
            from cadbench import general as unified
        else:
            from cadbench import unified

        model = unified.load()
        models = dict.fromkeys(models, unified)
        parsers = dict.fromkeys(models, model)
    else:
        parsers = {k: m.load() for k, m in models.items()}
    records = []
    for row in answers:
        kind, target = targets[row["id"]]
        rec = dict(author=row["author_id"], id=row["id"], kind=kind, nominal=False, edited=False)
        try:
            proposal = parsers[kind].inspect(row["prompt"])
            rec.update(compare(kind, target, proposal["request"]))
        except (ValueError, RuntimeError) as exc:
            rec["rejected"] = str(exc)
        records.append(rec)
    authors = {r["author"] for r in records}

    def counts(group):
        return dict(
            submitted=len(group),
            rejected=sum("rejected" in r for r in group),
            both=sum(r["nominal"] and r["edited"] for r in group),
        )

    report = dict(
        scope="Self-attested human replies. Rejections count as misses. Only aggregates may be shared.",
        mode="general"
        if use_general
        else "unified"
        if use_unified
        else "specialist selected by known task type",
        authors=len(authors),
        unanswered=len(authors) * len(targets) - len(records),
        overall=counts(records),
        groups={k: counts([r for r in records if r["kind"] == k]) for k in models},
        weights={
            m.WEIGHTS.name: hashlib.sha256(m.WEIGHTS.read_bytes()).hexdigest()
            for m in models.values()
        },
    )
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "summary.json", report)
    write_rows(out / "private.jsonl", records)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("answers", nargs="*", type=Path)
    p.add_argument("--output", required=True, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--general", action="store_true", help="Use the advanced shared checkpoint")
    mode.add_argument(
        "--unified", action="store_true", help="Use the shared checkpoint for every reply"
    )
    a = p.parse_args()
    if a.answers:
        score(a.answers, a.output, a.unified, a.general)
    else:
        render(a.output)
