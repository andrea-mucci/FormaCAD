"""Compile a small, typed subset of FreeCAD property links into Sketcher bindings.

Only constants, bounded identifiers and fixed operators reach setExpression.
Recompile on every native entry, including recipes from generated CAD files.
This module uses the standard library so it also runs inside FreeCAD.
"""

import math
import re

NAME = r"[A-Za-z_][A-Za-z_0-9]{0,63}"
NUMBER = r"[0-9]{1,12}(?:\.[0-9]{1,12})?"
TERM = re.compile(
    rf"(?P<owner><<{NAME}>>|{NAME})\.(?P<key>{NAME})"
    rf"(?:\s*/\s*(?P<div>{NUMBER}))?"
    rf"(?:\s*\+\s*(?P<offset>{NUMBER})\s+um)?"
)
DIMENSIONS = {6: "mm", 7: "mm", 8: "mm", 9: "deg", 11: "mm", 18: "mm"}
UNITS = {"App::PropertyLength": "mm", "App::PropertyDistance": "mm", "App::PropertyAngle": "deg"}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def finite(value):
    n = float(value)
    require(math.isfinite(n) and abs(n) <= 1e9, "invalid solver scalar")
    return n


def identifier(text):
    require(re.fullmatch(NAME, text), "unsupported identifier")
    return text


def driver(key, unit):
    require(unit in ("mm", "deg"), "unsupported driver units")
    return f"(Dimensions.Param_{identifier(key)} * 1 {unit})"


def compile_expression(text, unit, bag, used):
    """Compile property / scalar + micrometre offset and two-way max."""
    require(len(text) <= 512, "oversized sketch expression")

    def term(raw):
        match = TERM.fullmatch(raw.strip())
        require(match is not None, "unsupported sketch expression")
        require(
            match["owner"] in (bag["name"], f"<<{bag['label']}>>"),
            "unexpected sketch expression target",
        )
        key = match["key"]
        prop = bag["properties"].get(key)
        require(prop and prop["unit"] == unit, "missing or incompatible property")
        require(not key.startswith("Sketch_C") and key != "Pad_Length", "reserved driver name")
        used[key] = finite(prop["value"])
        value, expr = used[key], driver(key, unit)
        if match["div"]:
            divisor = finite(match["div"])
            require(divisor > 0, "zero divisor")
            value /= divisor
            expr += f" / {divisor!r}"
        if match["offset"]:
            require(unit == "mm", "expected length for micrometre offset")
            offset = finite(match["offset"])
            value += offset / 1000
            expr += f" + {offset!r} um"
        return value, expr

    maximum = re.fullmatch(r"max\(([^;()]+);([^;()]+)\)", text.strip())
    if maximum:
        a, left = term(maximum[1])
        b, right = term(maximum[2])
        return max(a, b), f"max({left}; {right})"
    return term(text)


def compile_bindings(solver, *, external_count=None):
    sketch = identifier(solver["sketch"])
    constraints = solver["constraints"]
    geometry = solver["geometry"]
    require(1 <= len(geometry) <= 256 and 1 <= len(constraints) <= 512, "invalid sketch size")
    require(type(solver["source_reversed"]) is bool, "invalid reversal")
    for g in geometry:
        require(
            g["kind"] in ("LineSegment", "ArcOfCircle", "GeomPoint")
            or (external_count is not None and g["kind"] == "Circle"),
            "unknown geometry",
        )
        require(type(g["construction"]) is bool, "invalid construction flag")
        values = {k: finite(v) for k, v in g["values"].items()}
        if g["kind"] == "GeomPoint":
            require(g["construction"] and abs(values["Z"]) < 1e-7, "unsupported sketch point")
        elif g["kind"] == "LineSegment":
            require(max(abs(values[k]) for k in ("StartZ", "EndZ")) < 1e-7, "nonplanar sketch line")
        else:
            require(
                abs(values["CenterZ"]) < 1e-7
                and abs(values["NormalZ"] - 1) < 1e-7
                and abs(values["NormalX"]) + abs(values["NormalY"]) < 1e-7,
                "unsupported arc direction",
            )
            require(
                values["Radius"] > 0
                and (
                    g["kind"] == "Circle"
                    or 0 < values["EndAngle"] - values["StartAngle"] < math.tau
                ),
                "invalid arc",
            )
    names = {}
    for i, c in enumerate(constraints):
        require(
            c.get("IsActive", "1") == "1" and c.get("IsDriving", "1") == "1",
            "inactive or non-driving constraint",
        )
        require(int(c["Type"]) in (*range(1, 15), 18), "unknown constraint")
        finite(c["Value"])
        if c.get("Name"):
            name = identifier(c["Name"])
            require(name not in names, "duplicate constraint name")
            names[name] = i
        ids = [int(c[k]) for k in ("First", "Second", "Third")]
        positions = [int(c[k + "Pos"]) for k in ("First", "Second", "Third")]
        require(
            all(n == -2000 or -2 - (external_count or 0) <= n < len(geometry) for n in ids),
            "geometry index out of range",
        )
        require(all(0 <= p <= 3 for p in positions), "invalid point index")
        for key, values in (("ElementIds", ids), ("ElementPositions", positions)):
            if key in c:
                require(
                    list(map(int, c[key].split())) == values, "inconsistent constraint references"
                )
    require(set(solver["expressions"]) <= {sketch}, "unsupported expressions outside sketch")
    links = {}
    for e in solver["expressions"].get(sketch, []):
        m = re.fullmatch(r"Constraints\[([0-9]{1,4})\]", e["path"])
        if m:
            i = int(m[1])
        else:
            m = re.fullmatch(rf"Constraints\.({NAME})", e["path"])
            require(m and m[1] in names, "unsupported expression path")
            i = names[m[1]]
        require(i not in links and i < len(constraints), "invalid expression target")
        links[i] = e["expression"]

    params, bindings, units = {}, {}, {}
    for i, c in enumerate(constraints):
        unit = DIMENSIONS.get(int(c["Type"]))
        if unit is None:
            require(i not in links, "expression attached to geometric constraint")
            continue
        value = finite(c["Value"])
        if unit == "deg":
            value = math.degrees(value)
        if i in links:
            target, expr = compile_expression(links[i], unit, solver["bag"], params)
            require(
                math.isclose(target, value, rel_tol=1e-8, abs_tol=1e-8), "stale sketch expression"
            )
        else:
            key = f"Sketch_C{i}"
            params[key], units[key] = value, unit
            expr = driver(key, unit)
        bindings[str(i)] = expr
    require(params, "no independent sketch dimensions")
    for key in params.keys() - units.keys():
        units[key] = solver["bag"]["properties"][key]["unit"]
    return params, bindings, units


def collapsed_profile(solver):
    """A zero-length boundary line can alternate between valid and singular solves."""
    for g in solver["geometry"]:
        if g["kind"] == "LineSegment" and not g["construction"]:
            v = g["values"]
            if math.hypot(*(float(v["Start" + k]) - float(v["End" + k]) for k in "XY")) < 1e-10:
                return True
    return False


def validate(node, params):
    """Check the compiled recipe again before passing any expressions to FreeCAD."""
    try:
        solver = node["solver"]
        _, bindings, units = compile_bindings(solver)
        if node["op"] == "extrude":
            require(
                node["plane"] == "XY"
                and node["h"] == "Pad_Length"
                and node["z"] == 0
                and not solver["source_reversed"],
                "unsupported solver extrusion",
            )
            require(finite(params["Pad_Length"]) > 0, "invalid pad length")
            units["Pad_Length"] = "mm"
        else:
            require(
                node["op"] == "revolve" and node["plane"] == "XZ" and node["angle"] == 360,
                "unsupported solver revolution",
            )
        require(
            solver["bindings"] == bindings and solver["units"] == units, "altered sketch bindings"
        )
        require(params.keys() == units.keys(), "unexpected solver parameters")
        for v in params.values():
            require(type(v) in (int, float), "nonnumeric driver")
            finite(v)
    except (AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed solver recipe") from exc


def recover(snapshot_graph, root):
    """Translate complete drivers only. Callers can retain a snapshot on rejection."""
    metadata = snapshot_graph["metadata"]
    try:
        objects = {o.get("name"): o for o in root.findall("ObjectData/Object")}
        constraints = objects[metadata["sketch"]].find(
            "Properties/Property[@name='Constraints']/ConstraintList"
        )
        require(
            len(constraints) == len(metadata["constraints"]) == int(constraints.get("count")),
            "incomplete constraint list",
        )
        bags = metadata["saved_numeric_properties"]
        require(len(bags) <= 1, "ambiguous property bags")
        bag = dict(name="", label="", properties={})
        for name, values in bags.items():
            props = {p.get("name"): p for p in objects[name].findall("Properties/Property")}
            label = props["Label"].find("String").get("value")
            labels = [
                p.get("value")
                for o in objects.values()
                for p in o.findall("Properties/Property[@name='Label']/String")
            ]
            require(labels.count(label) == 1, "ambiguous property bag label")
            bag = dict(
                name=identifier(name),
                label=identifier(label),
                properties={
                    k: dict(unit=UNITS[props[k].get("type")], value=v)
                    for k, v in values.items()
                    if props[k].get("type") in UNITS
                },
            )
        solver = {
            k: metadata[k]
            for k in ("sketch", "geometry", "constraints", "expressions", "source_reversed")
        }
        solver["bag"] = bag
        params, solver["bindings"], solver["units"] = compile_bindings(solver)
        feature = metadata["feature"]
        if snapshot_graph["nodes"][0]["op"] == "revolve":
            node = dict(id=feature, op="revolve", plane="XZ", angle=360, solver=solver)
        else:
            params["Pad_Length"] = snapshot_graph["parameters"]["Pad_Length"]
            solver["units"]["Pad_Length"] = "mm"
            node = dict(id=feature, op="extrude", plane="XY", z=0, h="Pad_Length", solver=solver)
        validate(node, params)
        require(
            not collapsed_profile(solver),
            "collapsed boundary segment gives unreliable repeated solves",
        )
        info = dict(
            metadata,
            history_scope="original_constraints",
            guards=[],
            scope="Rebuild the saved sketch geometry, constraints and typed driving expressions in Sketcher. Verify individual source edits before grading.",
        )
        return dict(parameters=params, nodes=[node], final=feature, metadata=info)
    except (AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("unsupported source sketch recipe") from exc
