"""Typed FCL relationships and read-only, revision-bound dimension probes.

The requirements are explicit user input. An extracted sentence or a CAD
receipt cannot supply a missing requirement. No functions here persist edits.
"""

import json
import sys
from dataclasses import asdict, dataclass
from fractions import Fraction

from . import kernel
from .console import unique
from .decision import FAIL
from .edit_check import verify_geometry
from .geometry import guidance, inspect_design
from .ground import Reading
from .reliable import dependencies
from .spec import FIELDS, TERM, UNITS, Design, expr, literal, require

_OPERATORS = {None: "copy", "+": "add", "-": "subtract", "*": "double", "/": "half"}


@dataclass(frozen=True)
class Equation:
    target: str
    source: str
    operation: str
    mm: str | None = None

    def __post_init__(self):
        require(type(self.target) is str and type(self.source) is str)
        require(
            self.source != self.target and UNITS.get(self.target) == UNITS.get(self.source) == "mm"
        )
        require(self.operation in _OPERATORS.values())
        if self.operation in ("add", "subtract"):
            require(type(self.mm) is str and literal(self.mm) == self.mm)
        else:
            require(self.mm is None)

    @classmethod
    def parse(cls, target, binding):
        term = TERM.fullmatch(expr(target, binding))
        require(term)
        return cls(target, term[1], _OPERATORS[term[2]], term[3] if term[2] in ("+", "-") else None)

    @property
    def binding(self):
        suffix = {"copy": "", "double": "*2", "half": "/2"}
        if self.mm is not None:
            return self.source + ("+" if self.operation == "add" else "-") + self.mm
        return self.source + suffix[self.operation]

    def record(self):
        return {k: v for k, v in asdict(self).items() if v is not None}


def describe(design):
    """Split literal inputs from dependencies. Ordering carries no meaning."""
    inspect_design(design)
    inputs, links = {}, []
    for field, term in design.items:
        if TERM.fullmatch(term):
            links.append(Equation.parse(field, term).record())
        else:
            inputs[field] = dict(value=term, unit=UNITS[field])
    return dict(family=design.family, inputs=inputs, links=links)


def compile_requirements(data):
    require(type(data) is dict and data.keys() == {"family", "inputs", "links"})
    family, inputs, links = data["family"], data["inputs"], data["links"]
    require(type(family) is str and family in FIELDS)
    require(type(inputs) is dict and type(links) is list)
    require(len(inputs) + len(links) == len(FIELDS[family]))
    pairs = {}
    for field, item in inputs.items():
        require(field in FIELDS[family] and type(item) is dict and item.keys() == {"value", "unit"})
        require(item["unit"] == UNITS[field] and type(item["value"]) is str)
        pairs[field] = literal(item["value"])
    for row in links:
        keys = {"target", "source", "operation"}
        require(type(row) is dict and row.keys() in (keys, keys | {"mm"}))
        edge = Equation(**row)
        require(edge.record() == row and edge.target in FIELDS[family] and edge.target not in pairs)
        pairs[edge.target] = edge.binding
    design = Design(family, tuple((k, pairs[k]) for k in FIELDS[family]))
    inspect_design(design)
    return design


def trace(design):
    """Compose the path to one independent driver as an exact affine map."""
    edges = dependencies(design)
    values = design.resolve()
    result = {}
    for field in edges:
        path = [field]
        scale, offset = Fraction(1), Fraction(0)
        while path[-1] in edges:
            link = edges[path[-1]]
            offset += scale * Fraction(link["offset_mm"])
            scale *= Fraction(link["scale"])
            path.append(link["driver"])
        require(values[field] == values[path[-1]] * scale + offset)
        result[field] = dict(driver=path[-1], path=path, scale=str(scale), offset_mm=str(offset))
    return result


def dimension_change(before, revision, driver, value):
    """Change one literal length. Independently check all slopes and invariants."""
    require(type(before) is Design and revision == before.rev)
    require(type(driver) is str and UNITS.get(driver) == "mm" and type(value) is str)
    spec = describe(before)
    require(driver in spec["inputs"])
    spec["inputs"][driver]["value"] = literal(value)
    after = compile_requirements(spec)
    paths = trace(before)
    require(after.rev != revision and trace(after) == paths)
    first, last = before.resolve(), after.resolve()
    shift = last[driver] - first[driver]
    changed, unchanged = {}, []
    for field in first:
        path = paths.get(field, dict(driver=field, scale="1", path=[field]))
        delta = last[field] - first[field]
        require(delta == (shift * Fraction(path["scale"]) if path["driver"] == driver else 0))
        if delta:
            changed[field] = dict(
                path=path["path"],
                before_mm=str(first[field]),
                after_mm=str(last[field]),
                delta_mm=str(delta),
            )
        else:
            unchanged.append(field)
    require(set(changed) == before.impact([driver]))
    old, new = inspect_design(before), inspect_design(after)
    consequences = {}
    for group in ("derived", "margins"):
        consequences[group] = {
            name: dict(before=item["value"], after=new[group][name]["value"], unit=item["unit"])
            for name, item in old[group].items()
            if new[group][name]["value"] != item["value"]
        }
    return after, dict(changed=changed, unchanged=unchanged, **consequences)


def contrast(before, proposal, driver, value):
    """Distinguish a structural mismatch from coincident input or output geometry."""
    intended, _ = dimension_change(before, before.rev, driver, value)
    other = Design.parse(proposal)
    inspect_design(other)
    require(before.family == other.family)
    nominal = before.resolve() == other.resolve()
    try:
        candidate, _ = dimension_change(other, other.rev, driver, value)
    except ValueError:
        after = "infeasible"
    else:
        after = "equal" if candidate.resolve() == intended.resolve() else "different"
    return dict(graph=before == other, nominal=nominal, edited=after)


def driver_range(design, field):
    """Project affine limits through the full graph. Recheck nonlinear conditions on edits."""
    require(field in describe(design)["inputs"] and UNITS[field] == "mm")
    facts = tuple((k, v, 1) for k, v in design.items if k != field)
    return guidance(Reading(design.family, (), facts, missing=field))


def probe(requirements, revision, driver, value, *, proposal=None):
    """Require exact editable intent, then rebuild both solids locally."""
    before = compile_requirements(requirements)
    after, effects = dimension_change(before, revision, driver, value)
    if proposal is not None:
        comparison = contrast(before, proposal, driver, value)
        if not comparison["graph"]:
            return dict(status="hold", approved=False, comparison=comparison)
    original = kernel.validate(before.line)
    require(original["status"] == "preview")
    measurements = verify_geometry(before, after, original, kernel.validate(after.line))
    require(set(measurements["witnesses"]) == set(effects["changed"]))
    return dict(
        status="measured preview",
        approved=False,
        revision=before.rev,
        original=before.line,
        edited=after.line,
        effects=effects,
        geometry=measurements,
    )


def dispatch(request):
    require(type(request) is dict)
    if request.keys() == {"text"}:
        from .equations import review

        return review(request["text"])
    if request.keys() == {"line", "driver"}:
        d = Design.parse(request["line"])
        return dict(
            status="affine limits",
            approved=False,
            revision=d.rev,
            bounds=driver_range(d, request["driver"]),
        )
    if request.keys() == {"line"}:
        d = Design.parse(request["line"])
        return dict(
            status="inspect",
            approved=False,
            revision=d.rev,
            requirements=describe(d),
            paths=trace(d),
        )
    keys = {"requirements", "revision", "driver", "value"}
    require(request.keys() in (keys, keys | {"proposal"}))
    require(type(request.get("proposal", "")) is str)
    return probe(**request)


if __name__ == "__main__":
    for raw in sys.stdin:
        try:
            require(len(raw) <= 16384)
            print(
                json.dumps(dispatch(json.loads(raw, object_pairs_hook=unique)), allow_nan=False),
                flush=True,
            )
        except FAIL:
            print('{"status":"hold","approved":false}', flush=True)
