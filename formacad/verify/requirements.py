"""Caller-owned checks and draft checks use the same interpreter but separate inputs."""

import math

from formacad.fdl.schema import Failure
from .measure import measure, diameters


def evaluate(shapes, checks, *, resolved=None):
    failures = []
    for check in checks:
        rid, feature, expected = "check", "metric", None
        actual = None
        try:
            rid = check["id"]
            feature = check.get("part", check["metric"])
            tol = check.get("tol", 1e-5)
            if type(tol) not in (int, float) or not math.isfinite(tol) or tol < 0:
                raise ValueError("invalid tolerance")
            if "fit" in check and check["metric"] == "clearance":
                from .fits import clearance, limits

                lower, upper = expected = clearance(check["fit"], resolved)
            else:
                lower = upper = expected = check["expected"]
                if type(expected) not in (int, float) or not math.isfinite(expected):
                    raise ValueError("use a finite nominal measurement")
            actual = measure(shapes, check)
            if "fit" in check:
                if check["metric"] != "clearance" or "pair" not in check:
                    raise ValueError("need ordered bore and shaft pair")
                fit = check["fit"]
                if "iso" in fit:
                    bands = limits(fit["nominal"], fit["iso"], resolved)
                    sizes = diameters({k: shapes[k] for k in check["pair"]})
                    for x, interval in zip(sizes, (bands.hole_mm, bands.shaft_mm)):
                        if not interval[0] - tol <= x <= interval[1] + tol:
                            expected, actual = interval, x
                            raise ArithmeticError
            if not math.isfinite(actual) or not lower - tol <= actual <= upper + tol:
                raise ArithmeticError
        except Exception as exc:
            hint = (
                "Revise the geometry for " + str(check["metric"])
                if type(exc) is ArithmeticError
                else "Check the measurement arguments and the resulting solids."
            )
            failures.append(Failure(rid, feature, expected, actual, hint).detail)
    return failures


def forecast(checks):
    """Minimum independent predictions for model drafts. These never replace the hidden tests."""
    global_metrics = set()
    details = set()
    for c in checks:
        kind = c.get("metric")
        tol = c.get("tol", 1e-5)
        if not isinstance(tol, (int, float)) or not isinstance(c.get("expected"), (int, float)):
            continue
        if not math.isfinite(tol) or tol < 0:
            continue
        limit = max(1e-5, abs(c["expected"]) * 0.005) if kind == "volume" else 0.01
        if tol > limit:
            continue
        if "part" not in c and "pair" not in c:
            global_metrics.add(kind)
        details.add(kind)
    missing = {"x", "y", "z", "bodies"} - global_metrics
    if not details.intersection(
        {"holes", "volume", "inside", "radius", "bore", "clearance", "distance"}
    ):
        missing.add("feature measurement")
    if not missing:
        return []
    return [
        Failure(
            "verification",
            "checks",
            sorted(missing),
            sorted(global_metrics),
            "Predict the full XYZ envelope, solid count and at least one feature.",
        ).detail
    ]
