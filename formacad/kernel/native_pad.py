"""Recover a fixed saved FreeCAD sketch and one editable extrusion in sketch coordinates.

The source document is never opened by FreeCAD. This reads stored millimetre values,
without solving constraints, replaying later operations or inferring physical scale.
"""

import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import cadquery as cq

from cadbench import native18 as document
from cadbench import native18_pad as primitives
from formacad.data.private_io import private_output


SCHEMA = "formacad.sketch-extrusion.v1"
ORIGIN = {"forward": 0, "reversed": -1, "symmetric": -0.5}


def require(condition):
    if not condition:
        raise ValueError("unsupported or inconsistent native pad")


def boolean(value):
    require(value in ("false", "true", "0", "1"))
    return value in ("true", "1")


def construction(geometry):
    """Older files use Construction, newer files use bit 1, some write both."""
    explicit = []
    flags = []
    for child in geometry["children"]:
        if child["tag"] == "Construction":
            explicit.append(boolean(child["attributes"]["value"]))
        if child["tag"] == "GeoExtensions":
            for item in child["children"]:
                attrs = item["attributes"]
                if attrs.get("type") == "Sketcher::SketchGeometryExtension":
                    bits = attrs["geometryModeFlags"]
                    require(re.fullmatch("[01]{1,64}", bits))
                    flags.append(bool(int(bits, 2) & 2))
    require(len(explicit) <= 1 and len(flags) <= 1 and len(set(explicit + flags)) == 1)
    return (explicit + flags)[0]


def profile_edge(geometry):
    if construction(geometry):
        return None
    children = [item for item in geometry["children"] if item["tag"] != "Construction"]
    children.append(dict(tag="Construction", attributes={"value": "0"}))
    return primitives.edge(dict(geometry, children=children))


def recover(graph, name):
    pad = graph["objects"][name]
    props = pad["properties"]
    require(pad["property_types"].get("Length") == "App::PropertyLength")
    require(name + ".Length" in graph["cached"])

    def field(key, default):
        if key in pad["property_types"]:
            return props[key]["value"]
        return default

    require(field("Type", None) == "0" and field("SideType", "0") == "0")
    require(field("AddSubType", "0") == "0" and boolean(field("AlongSketchNormal", "true")))
    for key in ("Suppress", "Suppressed", "UseCustomVector"):
        require(not boolean(field(key, "false")))
    for key in ("TaperAngle", "InnerTaperAngle", "Fit", "InnerFit", "Offset"):
        require(primitives.number(field(key, "0")) == 0)
    reverse = boolean(field("Reversed", "false"))
    symmetric = boolean(field("Midplane", "false"))
    links = [link for link in graph["links"] if link["owner"] == name]
    require(all(link["property"] in ("Profile", "ReferenceAxis") for link in links))
    profiles = [link for link in links if link["property"] == "Profile"]
    require(len(profiles) == 1 and profiles[0]["resolved"])
    sub = profiles[0]["detail"]["children"]
    require(not sub or sub == [dict(tag="Sub", attributes={"value": ""}, children=[])])
    sketch = profiles[0]["target"]
    source = graph["objects"][sketch]
    require(source["type"] == "Sketcher::SketchObject")
    require(set(pad["expressions"]) <= {"Length"})
    length = primitives.number(field("Length", None))
    if "Length" in pad["expressions"]:
        cache = graph["baseline"]["values"].get(name + ".Length", {})
        # The saved native Length property is in millimetres. A dimensionless
        # spreadsheet driver is usable only if it reproduces that stored number.
        require(cache.get("unit") in ("mm", "scalar") and cache.get("matches_stored_number"))
    return dict(
        schema=SCHEMA,
        source_sha256=graph["source_sha256"],
        feature=name,
        sketch=sketch,
        driver_unit=cache["unit"] if "Length" in pad["expressions"] else "literal",
        placement="symmetric" if symmetric else "reversed" if reverse else "forward",
        length_mm=length,
        geometry=source["geometry"],
    )


def extract_with_counts(path):
    """Count all declared pads. A failed archive read raises, unsupported pads are omitted."""
    graph = document.extract(path, include_types=True)
    graph["baseline"] = document.solve(graph)
    names = [key for key, obj in graph["objects"].items() if obj["type"] == "PartDesign::Pad"]
    result = []
    for name in names:
        try:
            recipe = recover(graph, name)
            build(recipe)
        except (ValueError, KeyError, TypeError, RuntimeError, ArithmeticError):
            continue
        result.append(recipe)
    return result, len(names)


def extract(path):
    return extract_with_counts(path)[0]


def profile(recipe):
    require(recipe["schema"] == SCHEMA and 0 < len(recipe["geometry"]) <= 256)
    edges = [edge for item in recipe["geometry"] if (edge := profile_edge(item)) is not None]
    require(edges)
    wires = cq.Wire.combine(edges, tol=1e-7)
    require(wires and all(wire.IsClosed() and wire.isValid() for wire in wires))
    require(sum(len(wire.Edges()) for wire in wires) == len(edges))
    loops = [cq.Face.makeFromWires(wire) for wire in wires]
    require(all(loop.isValid() and loop.Area() > 0 for loop in loops))
    outer = max(range(len(loops)), key=lambda i: loops[i].Area())
    area = loops[outer].Area() - sum(loop.Area() for i, loop in enumerate(loops) if i != outer)
    require(area > 0)
    border = wires.pop(outer)
    face = cq.Face.makeFromWires(border, wires)
    require(face.ShapeType() == "Face" and face.isValid() and len(face.innerWires()) == len(wires))
    require(len(face.Edges()) == len(edges) and math.isclose(face.Area(), area, rel_tol=1e-7))
    return face


def build(recipe):
    require(type(recipe["length_mm"]) in (int, float) and recipe["placement"] in ORIGIN)
    length = primitives.number(recipe["length_mm"])
    require(length > 0)
    face = profile(recipe)
    solid = cq.Solid.extrudeLinear(face.outerWire(), face.innerWires(), (0, 0, length))
    solid = solid.translate((0, 0, length * ORIGIN[recipe["placement"]]))
    require(solid.isValid() and len(solid.Solids()) == len(solid.Shells()) == 1)
    require(math.isclose(solid.Volume(), face.Area() * length, rel_tol=1e-7))
    return solid


def profile_key(recipe):
    """Conservative grouping fingerprint, not a proof of geometric equivalence.

    Merge tangent segments before measuring. Unordered edge lengths, distances
    between their centroids and area ignore placement, reflections and wire order.
    Different profiles can collide and near duplicates can cross rounding boundaries.
    """
    face = profile(recipe).clean()
    edges = face.Edges()
    centers = [edge.Center() for edge in edges]
    signature = [
        len(face.Wires()),
        round(face.Area(), 5),
        sorted(round(edge.Length(), 5) for edge in edges),
        sorted(round((a - b).Length, 5) for a, b in combinations(centers, 2)),
    ]
    return hashlib.sha256(json.dumps(signature).encode()).hexdigest()


def topology(shape):
    require(shape.isValid() and len(shape.Solids()) == len(shape.Shells()) == 1)
    return (
        len(shape.Vertices()),
        len(shape.Edges()),
        len(shape.Faces()),
        sorted(len(face.innerWires()) for face in shape.Faces()),
    )


def bounds(shape):
    box = shape.BoundingBox()
    return box.xmin, box.xmax, box.ymin, box.ymax, box.zmin, box.zmax


def verify_edit(recipe, *, output=None):
    """Reopen both solids. Check boundary counts, hole loops, volume and all extrema."""
    original = build(recipe)
    edited = build(dict(recipe, length_mm=recipe["length_mm"] * 1.1))
    require(topology(edited) == topology(original))
    require(math.isclose(edited.Volume(), original.Volume() * 1.1, rel_tol=1e-7))
    expected = [x if i < 4 else x * 1.1 for i, x in enumerate(bounds(original))]
    require(all(math.isclose(x, y, abs_tol=1e-6) for x, y in zip(expected, bounds(edited))))
    destination = None if output is None else Path(output)
    if destination is not None:
        private_output(destination)
    with TemporaryDirectory(dir=destination) as folder:
        stage = Path(folder)
        for name, solid in (("original", original), ("edited", edited)):
            path = str(stage / f"{name}.step")
            solid.exportStep(path)
            shapes = cq.importers.importStep(path).vals()
            require(len(shapes) == 1 and topology(shapes[0]) == topology(solid))
            require(math.isclose(shapes[0].Volume(), solid.Volume(), rel_tol=1e-7))
            require(
                all(
                    math.isclose(x, y, abs_tol=1e-6)
                    for x, y in zip(bounds(solid), bounds(shapes[0]))
                )
            )
        if destination is not None:
            (stage / "edited.json").write_text(
                json.dumps(dict(recipe, length_mm=recipe["length_mm"] * 1.1), allow_nan=False)
            )
            (stage / "recipe.json").write_text(json.dumps(recipe, allow_nan=False))
            for name in ("original.step", "edited.step", "edited.json", "recipe.json"):
                (stage / name).replace(destination / name)
