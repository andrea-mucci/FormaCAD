"""Translate a single preceding prism pattern or an all-edge PartDesign finish."""

import math
from .import_fc import _value, _number
from .sketch import require

LINEAR = "PartDesign::LinearPattern"
POLAR = "PartDesign::PolarPattern"
FILLET = "PartDesign::Fillet"
CHAMFER = "PartDesign::Chamfer"
LINKS = {
    LINEAR: {"Direction", "Originals", "BaseFeature"},
    POLAR: {"Axis", "Originals", "BaseFeature"},
    FILLET: {"Base", "BaseFeature"},
    CHAMFER: {"Base", "BaseFeature"},
}


def extend(
    name, kind, ps, previous, features, sketches, nodes, final, driven, expressions, flag, guards
):
    require(not flag(ps, "Suppressed"), "suppressed feature")

    def length(prop):
        return driven(name, [prop], _number(_value(ps, prop, "Float")), name + "_" + prop)

    if kind in (FILLET, CHAMFER):
        link = ps["Base"].find("LinkSub")
        require(
            link is not None
            and link.get("value") == previous
            and not len(link)
            and flag(ps, "UseAllEdges")
            and not flag(ps, "SupportTransform"),
            "expected all edges of preceding feature",
        )
        if kind == CHAMFER:
            require(_value(ps, "ChamferType", "Integer") == "0", "only equal-distance chamfers")
        op = "fillet" if kind == FILLET else "chamfer"
        size = length("Radius" if kind == FILLET else "Size")
        require(not expressions[name], "unsupported finish expressions")
        key = f"n{len(nodes)}"
        nodes.append(dict(id=key, op=op, a=final, size=size, selector="all"))
        features.append(dict(name=name, op=op, size=size, selector="all"))
        return key

    originals = ps["Originals"].find("LinkList")
    require(
        originals is not None and [c.get("value") for c in originals] == [previous],
        "pattern must repeat the immediately preceding feature",
    )
    require(
        _value(ps, "TransformMode", "Integer", "0") == "0"
        and _value(ps, "Mode", "Integer", "0") == "0"
        and _value(ps, "Occurrences2", "Integer", "1") == "1",
        "only one-direction feature extent patterns",
    )
    count = int(_value(ps, "Occurrences", "Integer"))
    require(2 <= count <= 64, "pattern count must be 2 to 64")
    require(features[-1]["op"] in ("pad", "pocket"), "expected a Pad or Pocket pattern seed")
    lookup = {n["id"]: n for n in nodes}
    last = lookup[final]
    # A first Pad with an inner loop can itself end in a cut. Its void is not the seed.
    expected = "union" if features[-1]["op"] == "pad" else "cut"
    require(len(features) >= 2 and last["op"] == expected, "pattern requires stock before the seed")
    seed = lookup[last["b"]]
    require(seed["op"] in ("box", "cylinder"), "expected one simple seed prism")
    sketch = features[-1]["sketch"]
    link = ps["Direction" if kind == LINEAR else "Axis"].find("LinkSub")
    require(
        link is not None and link.get("value") == sketch and len(link) == 1,
        "expected seed sketch axis",
    )
    axis = link[0].get("value")
    sign = -1 if flag(ps, "Reversed") else 1
    feature = dict(name=name, seed=previous, axis=axis, count=count, reversed=sign < 0)
    if kind == LINEAR:
        require(axis in ("H_Axis", "V_Axis"), "expected horizontal or vertical direction")
        extent = length("Length")
        feature.update(op="linear_pattern", extent=extent)
        guards.append(dict(type="positive", expression=extent, reason="nonpositive pattern length"))
    else:
        require(
            axis == "N_Axis" and seed["op"] == "cylinder",
            "polar pattern needs circular seed and sketch normal",
        )
        angle = _number(_value(ps, "Angle", "Float"))
        require(0 < angle <= 360, "invalid polar extent")
        feature.update(op="polar_pattern", angle_degrees=angle)
        origin = sketches[sketch]["translation_expressions"]
        cx, cy = origin["x"], origin["y"]
    require(not expressions[name], "unsupported pattern expression or driven count")
    for i in range(1, count):
        item = dict(seed, id=f"n{len(nodes)}")
        if kind == LINEAR:
            k = "x" if axis == "H_Axis" else "y"
            item[k] = f"({seed[k]})+({extent})*({sign * i})/{count - 1}"
        else:
            theta = math.radians(sign * i * angle / (count if angle == 360 else count - 1))
            c, s = math.cos(theta), math.sin(theta)
            dx, dy = f"(({seed['x']})-({cx}))", f"(({seed['y']})-({cy}))"
            item.update(x=f"({cx})+{c}*{dx}-{s}*{dy}", y=f"({cy})+{s}*{dx}+{c}*{dy}")
        nodes.append(item)
        key = f"n{len(nodes)}"
        nodes.append(dict(id=key, op=last["op"], a=final, b=item["id"]))
        final = key
    features.append(feature)
    return final
