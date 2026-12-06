"""Generate trusted parametric fixtures in FreeCAD's isolated Python runtime."""

import argparse
import json
import math
from pathlib import Path
import re
import resource
import sys
import time

import FreeCAD as App
import Part

VERSION = App.Version()
FIELDS = dict(w="SpanX", d="SpanY", t="Thickness", m="Margin", h="Bore")
X, Y, T, M, H = ("Dimensions." + n for n in FIELDS.values())


def feature(doc, kind, name, xyz, **sizes):
    shape = doc.addObject("Part::" + kind, name)
    sizes.update({"Placement.Base." + axis: value for axis, value in zip("xyz", xyz)})
    for prop, expr in sizes.items():
        shape.setExpression(prop, expr)
    return shape


def cut(doc, base, tool):
    result = doc.addObject("Part::Cut", "Difference")
    result.Base, result.Tool = base, tool
    base.Visibility = tool.Visibility = False
    return result


def build(doc, row):
    kind = row["kind"]
    if kind not in ("block", "plate", "tube", "washer", "tray"):
        raise ValueError("unsupported part family")
    used = dict(block="wdt", plate="wdtmh", tube="wth", washer="wth", tray="wdtm")
    dims = doc.addObject("App::VarSet", "Dimensions")
    for key in used[kind]:
        value = float(row[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid positive dimension {key}")
        dims.addProperty("App::PropertyLength", FIELDS[key], "Design")
        setattr(dims, FIELDS[key], value)

    z = f"-{T}/2"

    # Extend cutters 1 mm beyond exposed faces to avoid coplanar end caps.
    def drill(base, x, y):
        return cut(
            doc,
            base,
            feature(
                doc,
                "Cylinder",
                "Drill",
                (x, y, z + " - 1 mm"),
                Radius=H + "/2",
                Height=T + " + 2 mm",
            ),
        )

    if kind in ("tube", "washer"):
        outer = feature(doc, "Cylinder", "Outer", ("0 mm", "0 mm", z), Radius=X + "/2", Height=T)
        return drill(outer, "0 mm", "0 mm")

    base = feature(
        doc, "Box", "Stock", ("-" + X + "/2", "-" + Y + "/2", z), Length=X, Width=Y, Height=T
    )
    if kind == "tray":
        tool = feature(
            doc,
            "Box",
            "Pocket",
            (f"-{X}/2 + {M}", f"-{Y}/2 + {M}", f"{z} + {M}"),
            Length=f"{X} - 2*{M}",
            Width=f"{Y} - 2*{M}",
            Height=f"{T} - {M} + 1 mm",
        )
        return cut(doc, base, tool)
    if kind == "plate":
        for xsign in ("", "-"):
            for ysign in ("", "-"):
                base = drill(base, f"{xsign}({X}/2 - {M})", f"{ysign}({Y}/2 - {M})")
    return base


def check(doc, name):
    doc.recompute()
    for obj in doc.Objects:
        if not obj.isValid():
            raise ValueError(f"invalid feature {obj.Name}: {obj.State}")
    shape = doc.getObject(name).Shape
    if shape.isNull() or not shape.isValid() or len(shape.Solids) != 1 or not shape.Volume > 0:
        raise ValueError("expected one valid positive-volume solid")
    return shape


def generate(row, root):
    native = root / (row["id"] + ".FCStd")
    step = root / (row["id"] + ".step")
    if native.exists() or step.exists():
        raise FileExistsError("use a fresh artifact directory")
    doc = App.newDocument("Fixture")
    try:
        top = build(doc, row).Name
        vol = check(doc, top).Volume
        doc.saveAs(str(native))
    finally:
        App.closeDocument(doc.Name)

    doc = App.openDocument(str(native))
    try:
        for obj in doc.Objects:
            obj.touch()
        shape = check(doc, top)
        if not math.isclose(shape.Volume, vol, rel_tol=1e-9):
            raise ValueError("volume changed after reopen")
        shape.exportStep(str(step))
        if not step.stat().st_size:
            raise ValueError("empty STEP export")
        # Exercise a live dependency on the reopened file without changing the
        # persisted reference. A wider body must increase volume in every family.
        dims = doc.getObject("Dimensions")
        dims.SpanX = dims.SpanX.Value * 1.05
        if check(doc, top).Volume <= vol:
            raise ValueError("width perturbation did not propagate")
        if row["kind"] == "plate":
            for width in (float(row["w"]), float(row["w"]) * 1.05):
                dims.SpanX = width
                edited = check(doc, top)
                holes = [f.Surface for f in edited.Faces if isinstance(f.Surface, Part.Cylinder)]
                x = width / 2 - float(row["m"])
                y = float(row["d"]) / 2 - float(row["m"])
                expected = sorted((sx * x, sy * y) for sx in (-1, 1) for sy in (-1, 1))
                actual = sorted((round(h.Center.x, 8), round(h.Center.y, 8)) for h in holes)
                if len(holes) != 4 or any(
                    abs(h.Radius * 2 - float(row["h"])) > 1e-6 for h in holes
                ):
                    raise ValueError("plate hole count or diameter changed")
                if any(math.dist(a, b) > 1e-6 for a, b in zip(actual, expected)):
                    raise ValueError("plate mounting margins changed")
        return dict(
            volume_mm3=vol,
            result_feature=top,
            width_edit_ok=True,
            native_bytes=native.stat().st_size,
            step_bytes=step.stat().st_size,
        )
    finally:
        App.closeDocument(doc.Name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("artifacts", type=Path)
    args = p.parse_args()
    root = args.artifacts.resolve()
    root.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.inputs.open(encoding="utf8") as source, args.output.open("w", encoding="utf8") as out:
        for line in source:
            start, cpu = time.perf_counter(), time.process_time()
            result = dict(
                id=None,
                ok=False,
                version=".".join(VERSION[:3]),
                revision=VERSION[-1],
                occt_version=Part.OCC_VERSION,
                python=sys.version.split()[0],
                error=None,
            )
            try:
                row = json.loads(line)
                result["id"] = row["id"]
                if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}", row["id"]):
                    raise ValueError("invalid identifier")
                result.update(generate(row, root))
                result["ok"] = True
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
            result.update(
                seconds=time.perf_counter() - start,
                cpu_seconds=time.process_time() - cpu,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            print(json.dumps(result, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
