"""Compare supplied intervals with every source dimension of a compound spatial edit."""

from decimal import Decimal
import re

from formacad.kernel import compound_stock
from formacad.kernel.axial_program import require, scalar


def fields(program):
    """Expand linked cuts so a measurement of one occurrence cannot cover its neighbours."""
    compound_stock.validate(program)
    nominal = {key: program[key] for key in ("width", "length", "height")}
    nominal.update(zip(("center.x", "center.y", "center.z"), program["center"], strict=True))
    kinds = {"solid": program["solid"]}
    for name, group in sorted(program["groups"].items()):
        for index, (x, y) in enumerate(group["offsets"]):
            prefix = f"groups.{name}.{index}."
            nominal[prefix + "x"] = x
            nominal[prefix + "y"] = y
            nominal[prefix + "diameter"] = group["diameter"]
            through = group["depth"] == "through"
            kinds[prefix + "pilot"] = "through" if through else "blind"
            if not through:
                nominal[prefix + "depth"] = group["depth"]
            step = group["counterbore"]
            kinds[prefix + "shoulder"] = "present" if step else "absent"
            if step:
                for key in ("diameter", "depth"):
                    nominal[prefix + "counterbore." + key] = step[key]
    return nominal, kinds


def template(program, camera_sha256):
    nominal, kinds = fields(program)
    return dict(
        schema="formacad.source-measurements.v1",
        camera_sha256=camera_sha256,
        record_sha256=None,
        independent_same_specimen=False,
        observed=dict.fromkeys(kinds),
        measurements_mm={key: dict(value=None, bound=None) for key in nominal},
    )


def check(program, camera_sha256, packet, tolerance_mm):
    """Require the complete supplied error interval inside each nominal tolerance band."""
    require(scalar(tolerance_mm, 0, 0.5) and tolerance_mm > 0, "invalid source tolerance")
    expected = template(program, camera_sha256)
    compound_stock.keys(packet, expected)
    for key in ("schema", "camera_sha256"):
        require(packet[key] == expected[key], "wrong measurement schema or capture")
    digest = packet["record_sha256"]
    require(
        type(digest) is str
        and re.fullmatch("[0-9a-f]{64}", digest)
        and packet["independent_same_specimen"] is True,
        "independent record required",
    )
    nominal, kinds = fields(program)
    require(packet["observed"] == kinds, "stock or profile disagreement")
    readings = packet["measurements_mm"]
    compound_stock.keys(readings, nominal)
    worst = Decimal(0)
    for key, target in nominal.items():
        reading = readings[key]
        compound_stock.keys(reading, ("value", "bound"))
        value, bound = reading["value"], reading["bound"]
        require(
            scalar(value, -1e6, 1e6) and scalar(bound, 0, tolerance_mm) and bound > 0,
            "invalid reading or bound",
        )
        if not key.startswith("center.") and not key.endswith((".x", ".y")):
            require(value > bound, "nonpositive dimension interval")
        error = abs(Decimal(str(value)) - Decimal(str(target))) + Decimal(str(bound))
        require(
            error <= Decimal(str(tolerance_mm)), "measurement interval outside source tolerance"
        )
        worst = max(worst, error)
    return dict(
        stage="with supplied measurements",
        source_tolerance_mm=tolerance_mm,
        largest_discrepancy_plus_bound_mm=float(worst),
        record_authenticated=False,
        packet=packet,
    )
