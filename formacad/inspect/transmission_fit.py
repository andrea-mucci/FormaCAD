"""Cross-check transmission fit conventions on direct and reopened geometry.

This diagnostic consumes local kernel.validate receipts. It does not execute
CAD, authenticate receipts or grant design approval.
"""

from math import isfinite, sqrt

from formacad.fcl.geometry import inspect_design
from formacad.fcl.spec import Design, require


def _positive(value):
    require(type(value) in (int, float) and isfinite(value) and value > 0)
    return value


def inspect_fit(design: Design, receipt: dict) -> dict:
    """Require each fit to agree with the nominal graph within 1e-5 mm.

    The transmission kernel reports key_side_mm as the minimum lateral
    clearance. Infer square key width separately from volume and length.
    The motion ratio is a signed analytic cross-check of the selected order.
    """
    require(design.family == "transmission")
    inspect_design(design)
    require(receipt["status"] == "preview")
    result = receipt["result"]
    nominal = design.resolve()
    centre = nominal["module"] * (nominal["driver"] + nominal["driven"]) / 2
    ratio = -nominal["driver"] / nominal["driven"]
    require(abs(result["motion"]["ratio"] - float(ratio)) < 1e-10)
    report = {}
    for phase in ("direct", "step"):
        assembly = result[phase]
        require(assembly["solids"] == 14)
        errors = [abs(_positive(assembly["centre_mm"]) - float(centre))]
        for role in ("input", "output"):
            stack = assembly[role]
            shaft = _positive(stack["shaft_diameter_mm"])
            diameter_difference = _positive(stack["bore_mm"]) - shaft
            key_length = _positive(stack["key_length_mm"])
            key_width = sqrt(_positive(stack["volume_mm3"]["key"]) / key_length)
            require(type(stack["radial_mm"]) is list and len(stack["radial_mm"]) == 3)
            clearances = [_positive(stack["key_side_mm"])]
            clearances.extend(_positive(x) for x in stack["radial_mm"])
            errors.extend(
                (
                    abs(shaft - float(nominal["shaft"])),
                    abs(diameter_difference - float(nominal["gap"])),
                    abs(key_length - float(nominal["face"] - 4)),
                    abs(key_width - float(nominal["key"])),
                )
            )
            errors.extend(abs(2 * side - float(nominal["gap"])) for side in clearances)
        require(max(errors) < 1e-5)
        report[phase] = dict(max_error_mm=max(errors), stacks=2)
    return report
