"""FDL quantities. Values are fractions in mm, degrees and their powers."""

import math
from dataclasses import dataclass
from decimal import Context, Decimal
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class Quantity:
    value: Fraction
    length: int = 0
    angle: int = 0

    def __post_init__(self):
        if max(abs(self.length), abs(self.angle)) > 16:
            raise ValueError("unit exponent too large")
        if max(self.value.numerator.bit_length(), self.value.denominator.bit_length()) > 2048:
            raise ValueError("expression exceeds arithmetic precision budget")

    def require_like(self, other):
        if self.length != other.length or self.angle != other.angle:
            raise ValueError("incompatible dimensions")

    def combine(self, op, rhs):
        """Generalize the dimension checks in the original typed arithmetic."""
        if op in ("+", "-", "min", "max"):
            self.require_like(rhs)
            if op in ("min", "max"):
                return (min if op == "min" else max)(self, rhs, key=lambda x: x.value)
            delta = rhs.value if op == "+" else -rhs.value
            return Quantity(self.value + delta, self.length, self.angle)
        if op == "/":
            if rhs.value == 0:
                raise ValueError("division by zero")
            rhs = Quantity(1 / rhs.value, -rhs.length, -rhs.angle)
        elif op != "*":
            raise ValueError("unknown operator")
        return Quantity(self.value * rhs.value, self.length + rhs.length, self.angle + rhs.angle)

    def unary(self, function):
        if function == "neg":
            return Quantity(-self.value, self.length, self.angle)
        if function == "sqrt":
            if self.length % 2 or self.angle % 2 or self.value < 0:
                raise ValueError("sqrt requires a nonnegative value and even unit powers")
            numerator, denominator = self.value.as_integer_ratio()
            root = Fraction(math.isqrt(numerator), math.isqrt(denominator))
            if root * root != self.value:
                ctx = Context(prec=34)
                root = Fraction(ctx.sqrt(ctx.divide(Decimal(numerator), Decimal(denominator))))
            return Quantity(root, self.length // 2, self.angle // 2)
        if function not in ("sin", "cos"):
            raise ValueError("unknown function")
        self.require_like(UNITS["deg"])
        a = (self.value + (90 if function == "cos" else 0)) % 360
        sign = -1 if a >= 180 else 1
        a %= 180
        a = min(a, 180 - a)
        # Keep rational sines exact, including the zeros at quadrant boundaries.
        if a in (0, 30, 90):
            return Quantity(sign * {0: Fraction(0), 30: Fraction(1, 2), 90: Fraction(1)}[a])
        return Quantity(sign * Fraction(str(math.sin(math.radians(float(a))))))

    def as_unit(self, unit):
        scale = unit_scale(unit)
        self.require_like(scale)
        value = self.value / scale.value
        if unit == "count" and value.denominator != 1:
            raise ValueError("fractional count")
        return value


UNITS = {
    "1": Quantity(Fraction(1)),
    "count": Quantity(Fraction(1)),
    "deg": Quantity(Fraction(1), angle=1),
    "rad": Quantity(180 / Fraction(str(math.pi)), angle=1),
    "um": Quantity(Fraction(1, 1000), 1),
    "mm": Quantity(Fraction(1), 1),
    "cm": Quantity(Fraction(10), 1),
    "m": Quantity(Fraction(1000), 1),
    "in": Quantity(Fraction(127, 5), 1),
    "ft": Quantity(Fraction(1524, 5), 1),
    "mm2": Quantity(Fraction(1), 2),
    "mm3": Quantity(Fraction(1), 3),
    "cm2": Quantity(Fraction(100), 2),
    "cm3": Quantity(Fraction(1000), 3),
}
for alias, canonical in {"µm": "um", "μm": "um", "°": "deg", "mm²": "mm2", "mm³": "mm3"}.items():
    UNITS[alias] = UNITS[canonical]


def unit_scale(unit):
    if not isinstance(unit, str) or unit not in UNITS:
        raise ValueError("unknown unit")
    return UNITS[unit]
