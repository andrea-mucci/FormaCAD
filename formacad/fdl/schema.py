"""FDL 1.0, data only. Authorisation is never a document attribute."""

import json
import math
import re

CONTRACT = """M1 parts and ports. Distances mm, angles degrees. Scalars accept FDL expressions.

parts = [{id,features,at?:[x,y,z]}]. Features in order, each {id,op,...}.
* sketch: kind rectangle(width,height), circle(diameter), slot(length,width),
  polygon(points), line(points), arc(3 points), spline(points,closed?).
  points are [[u,v],...]. Optional plane XY/XZ/YZ, center [u,v], offset along
  normal (+Z/-Y/+X). Arc/line/spline paths open unless closed:true.
* extrude: sketch (id), distance along sketch normal. revolve: sketch, axis
  X/Y/Z (default Z), angle (default 360). loft: sketches (ids), ruled?:bool,
  inner?: [ids] for a vessel (ascending XY profiles, both rims at same Z).
  sweep: sketch, path (open sketch id). Each supports mode add (default), cut,
  intersect or new (save a separate tool when a body exists).
* hole: diameter, center?:[x,y], depth? (omit for through), face? top/bottom.
* linear_pattern: source (solid tool or hole id), count including source,
  step:[dx,dy,dz]. circular_pattern: source,count,angle? (per step, around Z).
  mirror: source, plane XY/XZ/YZ. boolean: tool (id), mode add/cut/intersect.
* fillet: radius. chamfer: distance. shell: thickness inward. All take face,
  e.g. "base.top", meaning a unique surviving end plane, or "top" (default).
* gear: module,teeth,face,bore,backlash,key? (slot width),key_depth? (radial).
* stdpart: kind bearing (size "6002"), key (width,height,length, sections
  2x2/3x3/4x4/5x5/6x6/8x7/10x8), screw (size "M3"/"M4"/"M5"/"M6"/"M8",length).
  Catalogue envelopes. Threads and cage omitted.
ports = [{id,part,feature,meaning}] with meaning axis/top/bottom/center/keyway.
assembly = [{kind:"fixed",part,at:[x,y,z]}] or {kind,a,b,offset?} where a,b
are port ids. Place b relative to a: coaxial (Z axes, optional
locked:true to transmit rotation), planar (opposite faces),
key (keyway to key center), gear_mesh (axis to axis along +X), slide (centers
with optional axis X/Y/Z, min,max). Offset along Z or slide axis. One parent
per child. By default independent parts keep their own origin.
"""

FIELDS = set("requirements params parts ports assembly checks process questions history".split())
OPS = set(
    (
        "sketch extrude revolve loft sweep hole linear_pattern circular_pattern "
        "mirror fillet chamfer shell boolean stdpart gear"
    ).split()
)
MATES = {"fixed", "coaxial", "planar", "key", "gear_mesh", "slide"}
IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,47}")


class Failure(ValueError):
    def __init__(self, requirement, feature, expected, measured, hint):
        super().__init__(hint)
        self.detail = dict(
            requirement=requirement,
            feature=feature,
            expected=expected,
            measured=measured,
            hint=hint,
        )


def require(ok, expected, feature="document", measured=None, hint="Correct the FDL field."):
    if not ok:
        raise Failure("FDL/1.0", feature, expected, measured, hint)


def _unique(items):
    result = {}
    for key, value in items:
        require(key not in result, "unique JSON keys", key)
        result[key] = value
    return result


def loads(raw):
    require(type(raw) is str and len(raw) <= 120_000, "one bounded JSON document")
    try:
        return json.loads(raw, object_pairs_hook=_unique)
    except (json.JSONDecodeError, RecursionError, ValueError) as e:
        if isinstance(e, Failure):
            raise
        raise Failure(
            "format", "document", "valid JSON", None, "Return a single JSON object."
        ) from e


def _bound(item, depth=0):
    require(depth < 16, "nesting <16")
    if type(item) is dict:
        require(len(item) <= 128 and all(type(k) is str for k in item), "bounded string keys")
        for value in item.values():
            _bound(value, depth + 1)
    elif type(item) is list:
        require(len(item) <= 256, "list length <=256")
        for value in item:
            _bound(value, depth + 1)
    elif type(item) in (float, int):
        require(abs(item) <= 1e9 and math.isfinite(item), "finite number")
    else:
        require(
            item is None or type(item) is bool or type(item) is str and len(item) <= 32000,
            "JSON scalar",
        )


def _objects(sequence, field):
    names = set()
    for entry in sequence:
        require(type(entry) is dict, "record", field)
        name = entry.get("id")
        require(
            type(name) is str and IDENT.fullmatch(name) and name not in names,
            "unique identifier",
            field,
            name,
        )
        names.add(name)
    return names


def text(value):
    return type(value) is str and bool(value.strip())


def validate(doc, *, route="B"):
    _bound(doc)
    require(type(doc) is dict and FIELDS <= doc.keys(), sorted(FIELDS))
    optional = {"version", "unused", "assumptions", "bindings", "decline"}
    if route == "D":
        optional.add("source")
    require(
        route in ("B", "D")
        and doc.keys() <= FIELDS | optional
        and doc.get("version", "1.0") == "1.0",
        "known fields, version 1.0",
    )
    for field in FIELDS | {"unused", "assumptions", "bindings"}:
        kind = dict if field in {"process", "params", "bindings"} else list
        require(type(doc.get(field, kind())) is kind, kind.__name__, field)
    require(all(text(s) for s in doc.get("assumptions", [])), "explicit assumptions")
    require(len(doc["questions"]) <= 2, "at most two questions")
    for q in doc["questions"]:
        require(
            type(q) is dict
            and set(q) == {"ask", "changes", "unsafe_default"}
            and all(text(s) for s in q.values()),
            "ask, changes and unsafe_default",
            "questions",
        )
    if doc["questions"] or "decline" in doc:
        require(
            not doc["parts"]
            and not doc.get("source")
            and not doc["assembly"]
            and ("decline" not in doc or text(doc["decline"]) and not doc["questions"]),
            "hold without a design or code",
        )
        return doc
    require(doc["requirements"] and doc["checks"], "nonempty requirements and checks")
    for field in ("requirements", "ports", "checks"):
        _objects(doc[field], field)
    require(all(text(r.get("text")) for r in doc["requirements"]), "requirement text")
    if route == "D":
        require(
            text(doc.get("source")) and not any(doc[k] for k in ("parts", "assembly", "ports")),
            "CadQuery source instead of features",
        )
        return doc
    require(0 < len(doc["parts"]) <= 48, "1 to 48 parts")
    ids = _objects(doc["parts"], "parts")
    for p in doc["parts"]:
        require(
            set(p) <= {"id", "features", "at"}
            and type(p.get("features")) is list
            and 0 < len(p["features"]) <= 80,
            "1 to 80 ordered features",
            p["id"],
        )
        _objects(p["features"], p["id"])
        for f in p["features"]:
            op = f.get("op")
            require(
                type(op) is str and op in OPS,
                "supported typed operation",
                f["id"],
                op,
                "Code is disabled in B." if op == "code" else "Use an FDL operation.",
            )
            for key in ("face", "edge", "selector", "edges"):
                if key in f and op != "gear":
                    require(
                        text(f[key]) and re.fullmatch(r"(?:[a-zA-Z]\w*\.)?(top|bottom)", f[key]),
                        "semantic selection",
                        f["id"],
                    )
    ports = {p["id"] for p in doc["ports"]}
    for p in doc["ports"]:
        require(
            p.get("part") in ids and text(p.get("feature")) and text(p.get("meaning")),
            "semantic feature port",
            p["id"],
        )
    for mate in doc["assembly"]:
        require(type(mate) is dict and mate.get("kind") in MATES, "typed mate")
        require(
            mate.get("part") in ids
            if mate["kind"] == "fixed"
            else mate.get("a") in ports and mate.get("b") in ports,
            "existing part or ports",
            "assembly",
        )
    return doc
