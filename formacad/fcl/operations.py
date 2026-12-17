"""Operations in the six existing kernels. A graph is inspectable, never executable code."""

from dataclasses import dataclass

from .cardinality import CAPACITY
from .obligations import OWNERS
from .spec import FIELDS, TERM, UNITS, require


@dataclass(frozen=True)
class Operation:
    verb: str
    object: str
    fields: str
    after: str = ""
    count: int | str = 1
    creates: str = ""


SCHEMA = {
    "plate": (
        Operation("extrude", "stock", "length width thickness", creates="plate"),
        Operation(
            "cut",
            "centred round blind pocket from top",
            "diameter depth",
            "stock",
            creates="pocket",
        ),
    ),
    "spindle": (
        Operation("turn", "spindle shaft", "shaft", creates="shaft spindle"),
        Operation("turn", "bearing journals", "seat", "spindle shaft", 2, "seat"),
        Operation("mount", "bearing envelopes", "", "bearing journals", 2, "bearing"),
        Operation("turn", "hub", "hub face", "spindle shaft", creates="hub"),
        Operation("fit", "common bore and keyway", "gap", "hub", creates="keyway"),
        Operation("seat", "square key", "key", "common bore and keyway", creates="key"),
    ),
    "gears": (
        Operation(
            "generate",
            "spur pair",
            "module driver driven face",
            count=2,
            creates="gear",
        ),
        Operation("bore", "common bores", "bore", "spur pair", 2, "bore"),
        Operation("mount", "fixed shafts", "shaft", "common bores", 2, "shaft"),
        Operation("mesh", "external pair", "backlash", "fixed shafts"),
    ),
    "transmission": (
        Operation(
            "generate",
            "spur pair",
            "module driver driven face",
            count=2,
            creates="gear",
        ),
        Operation("turn", "parallel shafts", "shaft", "spur pair", 2, "shaft"),
        Operation(
            "fit",
            "common bores and keyways",
            "gap",
            "parallel shafts",
            2,
            "bore keyway",
        ),
        Operation("seat", "square keys", "key", "common bores and keyways", 2, "key"),
        Operation(
            "mount",
            "journal and bearing envelopes",
            "",
            "parallel shafts",
            4,
            "seat bearing",
        ),
        Operation("retain", "split clips", "", "journal and bearing envelopes", 4, "clip"),
        Operation("mesh", "external pair", "backlash", "square keys"),
    ),
    "vase": (
        Operation(
            "loft",
            "outside profile",
            "foot waist shoulder mouth height",
            creates="body foot mouth",
        ),
        Operation(
            "shell",
            "variable radial wall",
            "lower upper floor",
            "outside profile",
            creates="floor",
        ),
        Operation(
            "pattern",
            "twisted flutes",
            "flutes amplitude twist",
            "variable radial wall",
            "flutes",
        ),
    ),
    "ornament": (
        Operation(
            "loft",
            "swollen profile",
            "foot mouth height swell",
            creates="body foot mouth",
        ),
        Operation("shell", "radial wall", "wall floor", "swollen profile", creates="floor"),
        Operation("pattern", "crossing ribs", "ribs bands relief twist", "radial wall", "ribs"),
    ),
}


def graph(plan, evidence, coverage):
    family = plan.family
    nodes, parts, bindings = {}, {}, {}
    sources, values = plan.sources(), plan.factmap()
    require(set(values) == set(FIELDS[family]) - {plan.missing} and len(values) == len(plan.facts))
    for op in SCHEMA[family]:
        require(op.object not in nodes and (not op.after or op.after in nodes))
        node = dict(
            operation=op.verb,
            target=op.object,
            after=op.after or None,
            count=values.get(op.count) if isinstance(op.count, str) else op.count,
            count_field=op.count if isinstance(op.count, str) else None,
            arguments={},
        )
        for item in op.creates.split():
            require(item not in parts)
            parts[item] = op.count
        for field in op.fields.split():
            require(field not in bindings)
            value = values.get(field)
            require(value is not None or field == plan.missing)
            term = TERM.fullmatch(value or "")
            if term:
                require(term[1] in FIELDS[family] and term[1] != field)
            binding = dict(
                owner=OWNERS[family][field],
                unit=UNITS[field],
                expression=value,
                input=term[1] if term else None,
                sentence=sources.get(field),
                basis=evidence.get(field, {}).get("basis"),
                pending=value is None,
            )
            node["arguments"][field] = binding
            bindings[field] = binding
        nodes[op.object] = node
    require(parts == CAPACITY[family] and set(bindings) == set(FIELDS[family]))
    for field in bindings:
        seen = set()
        while field:
            require(field not in seen)
            seen.add(field)
            field = bindings[field]["input"]
    return dict(
        schema="FCL/0.17",
        family=family,
        operations=list(nodes.values()),
        capacity=parts,
        sentences=coverage,
    )
