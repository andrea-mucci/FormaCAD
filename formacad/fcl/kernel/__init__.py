"""Read-only geometric previews of complete FCL designs."""

from ..spec import Design, envelope, require

__all__ = ["validate"]


def _check(design):
    values = design.resolve()
    match design.family:
        case "plate":
            from .plate import check

            return check(values)
        case "spindle":
            from .spindle import check

            result = check(values)
            require(
                all(
                    result[s]["solids"] == 5 and result[s]["pairs"] == 10
                    for s in ("direct", "step")
                )
            )
        case "transmission":
            from .transmission import check

            result = check(values)
            require(result["direct"]["solids"] == result["step"]["solids"] == 14)
        case "gears":
            from .gears import check

            result = check(values)
            require(
                result["direct"]["solids"] == result["step"]["solids"] == 4
                and result["bound_mm"] > 0
            )
        case "vase":
            from .vase import check

            result = check(values)
            require(result["passed"])
        case "ornament":
            from .ornament import check

            result = check(values)
            require(result["passed"] and result["direct"]["passed"] and result["step"]["passed"])
        case _:
            raise ValueError("unsupported family")
    return result


def validate(line: str) -> dict:
    """Check one uncited design in memory and after a temporary STEP round trip.

    A preview reports geometry measurements. A hold exposes only the failure
    category, without local paths or details of the underlying CAD exception.
    """
    # The transmission route uses unprefixed failure categories.
    transmission = isinstance(line, str) and line.startswith("transmission ")
    try:
        design = Design.parse(line)
        envelope(design)
    except (TypeError, ValueError) as exc:
        return dict(status="hold", hold_reason=type(exc).__name__ if transmission else "contract")
    try:
        return dict(status="preview", result=_check(design))
    except Exception as exc:
        prefix = "" if transmission else "cad "
        return dict(status="hold", hold_reason=prefix + type(exc).__name__)
