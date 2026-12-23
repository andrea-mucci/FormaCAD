"""Bounded expression language derived from the typed CAD formula parser.

Only numeric literals may have a unit suffix. Within expressions, an unsuffixed
number is a scalar. A bare feature argument takes the units of its input slot.
"""

import re
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter

from .units import UNITS, Quantity, unit_scale

_DECIMAL = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
_NAME = r"[A-Za-z][A-Za-z0-9_]{0,63}"
_TOKEN = re.compile(rf"{_DECIMAL}|mm[²³]|[µμ]m|{_NAME}|[°()+*/,-]|\s+|.")
_FUNCTIONS = ("min", "max", "sqrt", "sin", "cos")


def _literal(value, unit):
    if (
        not isinstance(value, str)
        or len(value) > 64
        or not re.fullmatch(rf"[+-]?{_DECIMAL}", value)
    ):
        raise ValueError("use a decimal string")
    return Quantity(Fraction(value)).combine("*", unit_scale(unit))


class _Formula:
    """Parse once to postfix notation so graph evaluation never recurses on links."""

    def __init__(self, formula):
        if type(formula) is not str or len(formula) > 1024:
            raise ValueError("expected expression up to 1024 characters")
        self.stack = [t for t in _TOKEN.findall(formula) if not t.isspace()][::-1]
        if not 0 < len(self.stack) <= 192:
            raise ValueError("expected 1 to 192 tokens")
        self.names = set()
        self.ops = []
        self._sum(0)
        if self.stack:
            raise ValueError("trailing terms")

    def _take(self, *options):
        if self.stack and self.stack[-1] in options:
            return self.stack.pop()

    def _atom(self, depth):
        if depth > 24 or not self.stack:
            raise ValueError("expression too deep or incomplete")
        if op := self._take("-", "+"):
            self._atom(depth + 1)
            if op == "-":
                self.ops.append("neg")
            return
        token = self.stack.pop()
        if re.fullmatch(_DECIMAL, token):
            unit = self.stack[-1] if self.stack else None
            self.ops.append(
                _literal(token, self.stack.pop() if unit != "1" and unit in UNITS else "1")
            )
            return
        if token == "(":
            self._sum(depth + 1)
        elif token in _FUNCTIONS and self._take("("):
            self._sum(depth + 1)
            if token in ("min", "max"):
                if not self._take(","):
                    raise ValueError("min/max need at least two arguments")
                self._sum(depth + 1)
                self.ops.append(token)
                while self._take(","):
                    self._sum(depth + 1)
                    self.ops.append(token)
            else:
                self.ops.append(token)
        elif re.fullmatch(_NAME, token):
            self.names.add(token)
            self.ops.append(("name", token))
            return
        else:
            raise ValueError("expected a number, parameter or function")
        if not self._take(")"):
            raise ValueError("missing closing parenthesis")

    def _product(self, depth):
        self._atom(depth)
        while op := self._take("*", "/"):
            self._atom(depth)
            self.ops.append(op)

    def _sum(self, depth):
        self._product(depth)
        while op := self._take("+", "-"):
            self._product(depth)
            self.ops.append(op)

    def evaluate(self, resolved):
        stack = []
        for op in self.ops:
            if isinstance(op, Quantity):
                stack.append(op)
            elif isinstance(op, tuple):
                if op[1] not in resolved:
                    raise ValueError("unknown parameter")
                stack.append(resolved[op[1]])
            elif op in ("neg", "sin", "cos", "sqrt"):
                stack.append(stack.pop().unary(op))
            else:
                rhs = stack.pop()
                stack.append(stack.pop().combine(op, rhs))
        return stack[0]


def resolve(params: dict) -> dict[str, Quantity]:
    """Resolve all links, including unused declarations, before building any bodies."""
    if type(params) is not dict or len(params) > 256:
        raise ValueError("expected up to 256 named parameters")
    graph = TopologicalSorter()
    formulas = {}
    values = {}
    for name, row in params.items():
        if type(name) is not str or not re.fullmatch(_NAME, name) or type(row) is not dict:
            raise ValueError("invalid parameter declaration")
        if row.keys() == {"value", "unit"}:
            values[name] = _literal(row["value"], row["unit"])
            graph.add(name)
        elif row.keys() == {"expr", "unit"}:
            formula = formulas[name] = _Formula(row["expr"])
            if formula.names - params.keys():
                raise ValueError(f"{name} references an unknown parameter")
            graph.add(name, *formula.names)
        else:
            raise ValueError(f"{name} needs a unit and exactly one value or expr")
    try:
        for name in graph.static_order():
            if name in formulas:
                values[name] = formulas[name].evaluate(values)
            values[name].as_unit(params[name]["unit"])
    except CycleError as exc:
        raise ValueError("cyclic parameter reference") from exc
    return {name: values[name] for name in params}


def amount(value, resolved: dict[str, Quantity], unit="mm") -> Fraction:
    """Resolve a typed slot, including optional explicit unit conversions."""
    scale = unit_scale(unit)
    if type(value) in (float, int):
        if type(value) is int and value.bit_length() > 2048:
            raise ValueError("number too large")
        quantity = Quantity(Fraction(str(value))).combine("*", scale)
    elif type(value) is str and len(value) <= 64 and re.fullmatch(rf"[+-]?{_DECIMAL}", value):
        quantity = _literal(value, unit)
    else:
        quantity = _Formula(value).evaluate(resolved)
    return quantity.as_unit(unit)


def number(value, resolved: dict[str, Quantity], unit="mm") -> float:
    """Convert to floating point only at the CAD boundary."""
    x = amount(value, resolved, unit)
    if x and not Fraction(1, 10**100) <= abs(x) <= 10**100:
        raise ValueError("number outside kernel arithmetic range")
    return float(x)
