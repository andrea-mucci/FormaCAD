"""Cross-check an edit against two trusted kernel previews, without running CAD.

Predictions use only the two programs. A worker's ideal values, motion calculations,
error summaries and pass flags can never witness a change in a solid.
"""

import json
from math import asin, fsum, pi, sqrt, ulp

from .geometry import inspect_design
from .spec import UNITS, Design, require


def _wheels(v):
    """Integrate the polygonal outline with either a round or a broached bore."""
    from .kernel._mesh import profile

    if "bore" in v:
        area = pi * (v["bore"] / 2) ** 2
    else:
        r = (v["shaft"] + v["gap"]) / 2
        w = (v["key"] + v["gap"]) / 2
        roof = (v["shaft"] + v["key"]) / 2 + v["gap"]
        strip = w * sqrt(r * r - w * w) + r * r * asin(w / r)
        area = pi * r * r + 2 * w * roof - strip
    volumes = []
    for side in ("driver", "driven"):
        rim = profile(v["module"], int(v[side]), v["backlash"]).tolist()
        twice = fsum(x * b - y * a for (x, y), (a, b) in zip(rim, rim[1:] + rim[:1], strict=True))
        volumes.append((twice / 2 - area) * v["face"])
    return volumes


def _spindle(v):
    from .kernel.spindle import Dimensions, analytic_volumes

    g, seat, shaft = v["gap"], v["seat"], v["shaft"]
    bearing = [seat + g, seat + 16]
    return dict(
        solids=5,
        pairs=10,
        diameters_mm=dict(
            shaft=[seat, shaft, seat], hub=[shaft + g, v["hub"]], left=bearing, right=bearing
        ),
        radial_mm=dict(left=g / 2, hub=g / 2, right=g / 2),
        sides_mm=dict(shaft=[g / 2] * 2, hub=[g / 2] * 2),
        end_mm=[g / 2] * 2,
        top_mm=g,
        shoulder_span_mm=v["face"] + 6,
        key_length_mm=v["face"] - 4,
        volume_mm3=analytic_volumes(Dimensions(**v)),
    )


def _transmission(v):
    g = v["gap"]
    centre = v["module"] * (v["driver"] + v["driven"]) / 2
    result = dict(solids=14, centre_mm=centre)
    for side, x, gear in zip(("input", "output"), (0.0, centre), _wheels(v), strict=True):
        result[side] = dict(
            axis_mm=x,
            shaft_diameter_mm=v["shaft"],
            bore_mm=v["shaft"] + g,
            shaft_length_mm=v["face"] + 25.3,
            radial_mm=[g / 2] * 3,
            key_side_mm=g / 2,
            key_length_mm=v["face"] - 4,
            axial_mm=[0.05] * 4,
            groove_engagement_mm=0.6,
            retention_overlap_mm=2 - g / 2,
            volume_mm3=dict(key=v["key"] ** 2 * (v["face"] - 4), gear=gear),
        )
    return result


def _predict(family, v):
    if family == "plate":
        stock = v["length"] * v["width"] * v["thickness"]
        return dict(
            solids=1,
            **{k + "_mm": x for k, x in v.items()},
            remaining_mm=v["thickness"] - v["depth"],
            volume_mm3=stock - pi * v["diameter"] ** 2 * v["depth"] / 4,
        )
    if family == "spindle":
        return _spindle(v)
    if family == "gears":
        return dict(
            solids=4,
            shaft_mm=[v["shaft"]] * 2,
            face_mm=[v["face"]] * 2,
            bore_mm=[v["bore"]] * 2,
            wheel_mm3=_wheels(v),
        )
    if family == "transmission":
        return _transmission(v)

    from .kernel import ornament, vase

    if family == "vase":
        material, capacity = vase.volumes(v)
        counts = dict(flutes=int(v["flutes"]))
    else:
        material, capacity = ornament.ideal_volumes(v)
        counts = dict(ribs=int(v["ribs"]))
    return dict(
        solids=1,
        topology=dict(euler=2, faces=5, cutouts=1),
        height_mm=v["height"],
        floor_mm=v["floor"],
        profile_mm={
            k: x for k, x in v.items() if UNITS[k] == "mm" and k not in ("height", "floor")
        },
        measured_mm3=material,
        measured_cavity_ml=capacity / 1000,
        **counts,
    )


def _read(expected, actual, path=""):
    """Read only named measurements. Lists have fixed arity and counts are exact."""
    if type(expected) is dict:
        require(type(actual) is dict)
        for k, x in expected.items():
            yield from _read(x, actual[k], f"{path}.{k}" if path else k)
    elif type(expected) is list:
        require(type(actual) is list)
        for i, (x, y) in enumerate(zip(expected, actual, strict=True)):
            yield from _read(x, y, f"{path}[{i}]")
    else:
        require(type(actual) in (float, int))
        require(type(expected) is not int or type(actual) is int)
        yield path, actual


def _views(family, expected, report):
    require(type(report) is dict and report.keys() == {"status", "result"})
    require(type(report["status"]) is str and report["status"] == "preview")
    require(type(report["result"]) is dict)
    json.dumps(report, allow_nan=False)
    result = report["result"]
    views = {"nominal": dict(_read(expected, expected))}
    for kind in ("direct", "step"):
        row = result[kind]
        require(type(row) is dict)
        if family in ("vase", "ornament"):
            require(result["passed"] is True and row["passed"] is True and row["failed"] == [])
            require(type(row["topology"]) is dict and row["topology"]["passed"] is True)
            # Multiple independent sections must agree. Rib sample count varies by profile.
            name = "flutes" if family == "vase" else "ribs"
            samples = row["flute_counts" if family == "vase" else "rib_counts"]
            require(type(samples) is list and 2 <= len(samples) <= 10)
            if family == "vase":
                require(len(samples) == 8)
            else:
                require(len(samples) == len(result["direct"]["rib_counts"]))
            require(all(type(n) is int and n == expected[name] for n in samples))
            row = row | {name: samples[0]}
        views[kind] = dict(_read(expected, row))
    return views


def _tolerance(family, path, value):
    if type(value) is int:
        return 0
    if path.startswith("profile_mm."):
        return 0.02
    if "mm3" in path or path.endswith("_ml"):
        relative = {"vase": 0.001, "ornament": 0.001, "gears": 1e-6}.get(family, 1e-7)
        return relative * abs(value)
    return 1e-6


def _visible(a, b, threshold):
    # A decimal at the resolution limit can round to either side when
    # subtracting two much larger binary coordinates. Abstain on that edge.
    return abs(a - b) > threshold + 4 * (ulp(a) + ulp(b))


def _compare(family, name, first, last):
    rows = {}
    for kind, view in first.items():
        a, b = view[name], last[kind][name]
        rows[kind] = dict(before=a, after=b, change=b - a)
    goal = rows["nominal"]
    lo, hi = (_tolerance(family, name, goal[k]) for k in ("before", "after"))
    for key, limit in (("before", lo), ("after", hi), ("change", lo + hi)):
        direct, step = rows["direct"][key], rows["step"][key]
        if max(abs(x - goal[key]) for x in (direct, step)) > limit or abs(step - direct) > limit:
            raise ValueError(f"{name} {key} mismatch")
    # A modelled difference just above the resolution limit can still be
    # below it on a measured body. Count only differences visible in both.
    visible = all(_visible(row["before"], row["after"], lo + hi) for row in rows.values())
    return rows, visible


def verify_geometry(before: Design, after: Design, original: dict, edited: dict) -> dict:
    """Verify both endpoints and signed changes, including measurements expected to stay fixed.

    Each changed input must contribute measurably even with the other edited fields
    held at their new values. This checks geometric consequences, not provenance or
    whether a particular expression was intended. Both previews must be trusted.
    """
    require(type(before) is Design and type(after) is Design and before.family == after.family)
    family = before.family
    inspect_design(before)
    inspect_design(after)
    old, new = ({k: float(x) for k, x in d.resolve().items()} for d in (before, after))
    try:
        first = _views(family, _predict(family, old), original)
        last = _views(family, _predict(family, new), edited)
        measurements, changed = {}, []
        for name in first["nominal"]:
            measurements[name], visible = _compare(family, name, first, last)
            if visible:
                changed.append(name)
        require(changed)
        witnesses, observed = {}, []
        for field in old:
            if old[field] == new[field]:
                continue
            if field in ("bands", "twist"):
                raise ValueError(f"unobserved edit to {field}")
            # A large source edit must not conceal a missing effect on a linked dimension.
            alternative = _predict(family, new | {field: old[field]})
            frozen = dict(_read(alternative, alternative))
            paths = []
            for name in changed:
                value = last["nominal"][name]
                if _visible(value, frozen[name], 2 * _tolerance(family, name, value)):
                    paths.append(name)
            if not paths:
                raise ValueError(f"unobserved edit to {field}")
            witnesses[field] = paths
            if any(
                "mm3" not in p and not p.endswith(("_ml", "axis_mm", "centre_mm")) for p in paths
            ):
                observed.append(field)
        require(witnesses)
    except (KeyError, TypeError, ArithmeticError, RecursionError) as exc:
        raise ValueError("invalid geometry record") from exc
    return dict(
        checked=list(measurements),
        changed=changed,
        measurements=measurements,
        witnesses=witnesses,
        observed_fields=observed,
        indirect_fields=[k for k in witnesses if k not in observed],
        limits=(
            "Only named measurements above tolerance witness changes. Volumes and assembly "
            "spacing are indirect evidence and cannot uniquely recover inputs. Vessel samples "
            "do not verify twist or band edits. No strength or manufacturing assessment."
        ),
    )
