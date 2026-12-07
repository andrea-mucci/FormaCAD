"""Optional same-specimen instrument evidence for a reviewed reconstruction."""

from decimal import Decimal
import hashlib

from formacad.data.private_io import read_unique
from formacad.kernel.axial_program import require, scalar


def discrepancy(predicted, reading, bound, tolerance):
    require(
        all(scalar(v, 0, 100000) and v > 0 for v in (predicted, reading, bound, tolerance))
        and reading > bound
        and tolerance <= 0.5,
        "invalid height interval",
    )
    error = abs(Decimal(str(predicted)) - Decimal(str(reading))) + Decimal(str(bound))
    require(error <= Decimal(str(tolerance)), "independent height disagrees")
    return float(error)


def packet(folder, name, camera_sha256, fields):
    record, log = folder / (name + ".json"), folder / (name + ".log")
    for path, limit in ((record, 16384), (log, 8 * 1024**2)):
        require(
            path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit,
            "source evidence missing",
        )
    data = read_unique(record)
    common = {"schema", "camera_sha256", "log_sha256", "independent_same_specimen"}
    require(type(data) is dict and set(data) == common | fields, "invalid source evidence")
    raw = log.read_bytes()
    require(
        data["schema"] == f"formacad.{name}-check.v1"
        and data["independent_same_specimen"] is True
        and raw.strip()
        and data["camera_sha256"] == camera_sha256
        and data["log_sha256"] == hashlib.sha256(raw).hexdigest(),
        "unbound source evidence",
    )
    return data


def height(folder, camera_sha256, predicted):
    data = packet(folder, "height", camera_sha256, {"reading_mm", "bound_mm", "tolerance_mm"})
    error = discrepancy(predicted, data["reading_mm"], data["bound_mm"], data["tolerance_mm"])
    return dict(
        stage="with supplied measurements",
        source_height_only=True,
        record_authenticated=False,
        discrepancy_plus_bound_mm=error,
        record=data,
    )


def counts(program):
    # Called only with a validated stock program. Expand every linked occurrence.
    from formacad.kernel import compound_stock, pedestal

    result = dict(blind=0, through=0, shoulders=0, sealed=0)
    if "groups" in program:
        for *_, through, shoulder in compound_stock.cuts(program):
            result["through" if through else "blind"] += 1
            result["shoulders"] += int(shoulder is not None)
    elif program.get("schema") != pedestal.SCHEMA:
        result["through" if program["through"] else "blind"] = 1
    return result


def interior(folder, camera_sha256, program):
    data = packet(
        folder,
        "interior",
        camera_sha256,
        {"method", "detection_limit_mm", "required_limit_mm", "observed"},
    )
    require(
        data["method"] in ("ct", "serial_section")
        and scalar(data["detection_limit_mm"], 0, 100000)
        and scalar(data["required_limit_mm"], 0, 100000)
        and 0 < data["detection_limit_mm"] <= data["required_limit_mm"],
        "missing independent inspection limits",
    )
    observed = data["observed"]
    require(
        type(observed) is dict
        and all(type(n) is int for n in observed.values())
        and observed == counts(program),
        "interior counts disagree",
    )
    return dict(
        stage="with supplied measurements",
        counts_only=True,
        record_authenticated=False,
        warning="Check specimen identity and detection limits independently. Equal counts cannot establish feature location, shape or completeness.",
        record=data,
    )
