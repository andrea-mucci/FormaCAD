"""Rebuild one local, fixed sketch extrusion with an editable length."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cadquery as cq

from .inventory16 import check


def number(v):
    try:
        x = float(v)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid numeric field") from None
    check(math.isfinite(x) and abs(x) <= 1e5, "invalid or excessive dimension")
    return x


def edge(g):
    tags = {c["tag"]: c["attributes"] for c in g["children"]}
    check(len(tags) == len(g["children"]), "duplicate geometry field")
    flag = tags.get("Construction", {}).get("value")
    if flag == "1":
        return None
    check(flag == "0", "unknown construction status")
    kind = g["attributes"].get("type")

    def point(a, key):
        check(abs(number(a.get(key + "Z"))) < 1e-8, "nonplanar sketch")
        return tuple(number(a.get(key + k)) for k in "XY") + (0.0,)

    if kind == "Part::GeomLineSegment":
        a = tags.get("LineSegment", {})
        return cq.Edge.makeLine(point(a, "Start"), point(a, "End"))
    check(kind in ("Part::GeomCircle", "Part::GeomArcOfCircle"), "unsupported sketch primitive")
    a = tags.get("Circle" if kind == "Part::GeomCircle" else "ArcOfCircle", {})
    center = point(a, "Center")
    check(
        all(abs(number(a.get("Normal" + k)) - v) < 1e-8 for k, v in zip("XYZ", (0, 0, 1))),
        "unsupported curve normal",
    )
    radius = number(a.get("Radius"))
    check(radius > 0, "invalid radius")
    if kind == "Part::GeomCircle":
        return cq.Edge.makeCircle(radius, center)
    start, end, offset = (number(a.get(k)) for k in ("StartAngle", "EndAngle", "AngleXU"))
    check(0 < end - start < math.tau, "invalid arc interval")

    def at(t):
        return (
            center[0] + radius * math.cos(offset + t),
            center[1] + radius * math.sin(offset + t),
            0,
        )

    return cq.Edge.makeThreePointArc(at(start), at((start + end) / 2), at(end))


def recipe(graph, name):
    pad = graph["objects"].get(name, {})
    check(pad.get("type") == "PartDesign::Pad", "select a pad")
    props = pad["properties"]

    def field(k, default=None):
        return props.get(k, {}).get("value", default)

    check(
        field("Type") == "0"
        and field("SideType", "0") == "0"
        and field("Midplane", "false") == "false"
        and field("Reversed", "false") == "false"
        and field("UseCustomVector", "false") == "false"
        and field("AlongSketchNormal", "true") == "true"
        and number(field("TaperAngle", "0")) == 0,
        "requires a straight forward length pad",
    )
    refs = [r for r in graph["links"] if r["owner"] == name]
    profiles = [r for r in refs if r["property"] == "Profile"]
    check(
        len(profiles) == 1
        and profiles[0]["resolved"]
        and not profiles[0]["detail"]["children"]
        and not any(r["property"] == "BaseFeature" for r in refs),
        "requires an independent whole sketch profile",
    )
    sketch = profiles[0]["target"]
    obj = graph["objects"][sketch]
    check(obj["type"] == "Sketcher::SketchObject", "unsupported profile")
    current = graph.get("edited", graph["baseline"])
    if "edited" in graph:
        check(
            not any(
                k.startswith(sketch + ".") for k in [*current["changed"], *current["unresolved"]]
            ),
            "profile may need sketch solving",
        )
    check(set(pad["expressions"]) <= {"Length"}, "unsupported driven pad option")
    height = number(field("Length"))
    if "Length" in pad["expressions"]:
        key = name + ".Length"
        base = graph["baseline"]["values"].get(key, {})
        check(
            base.get("matches_stored_number") and base.get("unit") == "mm",
            "unverified stored length",
        )
        height = current["values"][key]["value"]
    return dict(
        schema="formacad.local-pad.v1",
        source_sha256=graph["source_sha256"],
        feature=name,
        sketch=sketch,
        length_mm=height,
        geometry=obj["geometry"],
        scope="Fixed solved profile in local XY. Independent forward extrusion only.",
    )


def rebuild(r, out):
    check(
        r.get("schema") == "formacad.local-pad.v1" and 0 < len(r.get("geometry", [])) <= 256,
        "unsupported recipe",
    )
    length = number(r.get("length_mm"))
    check(length > 0, "length must be positive")
    edges = [e for g in r["geometry"] if (e := edge(g)) is not None]
    check(edges, "empty profile")
    wires = cq.Wire.combine(edges, tol=1e-7)
    check(
        len(wires) == 1 and wires[0].IsClosed() and len(wires[0].Edges()) == len(edges),
        "requires one closed loop",
    )
    face = cq.Face.makeFromWires(wires[0])
    check(face.isValid() and face.Area() > 0, "invalid face")
    solid = cq.Solid.extrudeLinear(wires[0], [], (0, 0, length))
    check(
        solid.isValid()
        and len(solid.Solids()) == 1
        and math.isclose(solid.Volume(), face.Area() * length, rel_tol=1e-7),
        "invalid extrusion",
    )
    out = Path(out)
    check(not out.exists(), "choose a new directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "pad"
        stage.mkdir(mode=0o700)
        step = stage / "local.step"
        solid.exportStep(str(step))
        restored = cq.importers.importStep(str(step)).val()
        check(
            restored.isValid()
            and len(restored.Solids()) == 1
            and math.isclose(restored.Volume(), solid.Volume(), rel_tol=1e-7),
            "STEP round trip failed",
        )
        result = dict(
            length_mm=length,
            area_mm2=face.Area(),
            volume_mm3=solid.Volume(),
            step_volume_mm3=restored.Volume(),
            frame="local sketch XY",
            full_design=False,
        )
        for name, data in [("recipe", r), ("result", result)]:
            (stage / (name + ".json")).write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n"
            )
        stage.rename(out)
    return result


def export(graph, name, out):
    return rebuild(recipe(graph, name), out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", type=Path)
    p.add_argument("--length", type=float, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    from .organic16 import blob, unique

    try:
        r = json.loads(
            blob(args.recipe.parent, args.recipe.name, 4 * 1024**2), object_pairs_hook=unique
        )
        print(json.dumps(rebuild(dict(r, length_mm=args.length), args.output), indent=2))
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
