"""Small, closed construction language. Each field has exactly one source in the request."""

from dataclasses import dataclass
from itertools import combinations
import math
from types import MappingProxyType
from typing import Mapping


OPERANDS = {
    "plate": ("length", "width", "thickness"),
    "drill": ("bore", "inset"),
    "pocket": ("diameter", "depth"),
    "ring": ("diameter", "bore", "height"),
    "seat": ("wall", "clearance", "tolerance"),
    "planter": ("diameter", "height", "wall", "floor"),
    "spiral": ("ribs", "twist"),
    "drain": ("drains", "bore"),
    "saucer": ("clearance",),
}
OPS = tuple(OPERANDS)
FIELDS = tuple(dict.fromkeys(field for fields in OPERANDS.values() for field in fields))


def _options(first, *rest):
    for size in range(len(rest) + 1):
        for extra in combinations(rest, size):
            yield (first, *extra)


PROGRAMS = (
    *_options("plate", "drill", "pocket"),
    ("ring", "seat"),
    *_options("planter", "spiral", "drain", "saucer"),
)


# Keep the original tuple order and output shapes for existing checkpoints.
ASSEMBLY_OPERANDS = {
    **OPERANDS,
    "shaft": ("diameter", "length"),
    "bushings": ("wall", "height", "flange", "clearance", "tolerance"),
    "housing": ("span", "shell"),
    "spacer": (),
}
ASSEMBLY_OPS = tuple(ASSEMBLY_OPERANDS)
ASSEMBLY_FIELDS = tuple(dict.fromkeys(f for group in ASSEMBLY_OPERANDS.values() for f in group))
ASSEMBLY_PROGRAMS = (
    *PROGRAMS,
    ("shaft", "bushings", "housing"),
    ("shaft", "bushings", "housing", "spacer"),
)


def required(ops: tuple[str, ...]) -> tuple[str, ...]:
    if ops not in ASSEMBLY_PROGRAMS:
        raise ValueError("unsupported operation sequence")
    return tuple(name for op in ops for name in ASSEMBLY_OPERANDS[op])


@dataclass(frozen=True)
class Program:
    ops: tuple[str, ...]
    values: Mapping[str, float]

    def __post_init__(self):
        if not isinstance(self.values, Mapping) or set(self.values) != set(required(self.ops)):
            raise ValueError("missing or extra design parameters")
        copied = {}
        for key in required(self.ops):
            value = self.values[key]
            if type(value) not in (int, float) or abs(value) > 1e6 or not math.isfinite(value):
                raise ValueError("invalid design parameter")
            if key in {"ribs", "drains"}:
                if int(value) != value:
                    raise ValueError("noninteger pattern count")
                copied[key] = int(value)
            else:
                copied[key] = float(value)
        object.__setattr__(self, "values", MappingProxyType(copied))

    def to_dict(self):
        return {"ops": list(self.ops), "values": dict(self.values)}

    @classmethod
    def from_dict(cls, data):
        if (
            not isinstance(data, dict)
            or set(data) != {"ops", "values"}
            or not isinstance(data["ops"], list)
        ):
            raise ValueError("expected operations and named values")
        return cls(tuple(data["ops"]), data["values"])
