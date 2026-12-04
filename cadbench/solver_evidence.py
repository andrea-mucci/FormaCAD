"""Compare reopened native constraints with separately recomputed source states."""

import math


def audit(report, native, digest, references, patches):
    cases = report["cases"]
    probes = native["probes"]
    if (
        report["source_sha256"] != digest
        or len(cases) != len(references)
        or len(cases) != len(probes)
        or len(cases) != len(patches) + 1
    ):
        raise ValueError("source evidence identity or length mismatch")
    dimensions = {"Distance", "DistanceX", "DistanceY", "Angle", "Radius", "Diameter"}
    result = dict(states=0, relations=0, dimensions=0, max_abs_error=0.0)
    for i, (case, probe, patch) in enumerate(zip(cases, probes, [{}, *patches], strict=True)):
        if (
            "error" in case
            or case["set"] != patch
            or probe["edit"] != patch
            or case["sha256"] != references[i]["sha256"]
        ):
            raise ValueError("source evidence does not match requested patch or reference")
        if not all(c["fully_constrained"] and c["dof"] == 0 for c in (case, probe)):
            raise ValueError("unresolved sketch degrees of freedom")
        if case.get("frames") != probe.get("frames"):
            raise ValueError("changed sketch frame, support or external link")
        if "frames" in case:
            result["frames"] = case["frames"]
        relations = case["relations"]
        if (
            not relations
            or relations != probe["relations"]
            or len(relations) != case["constraint_count"]
        ):
            raise ValueError("constraint types or referenced geometry changed")
        for relation, a, b in zip(relations, case["datums"], probe["datums"], strict=True):
            if relation[0] in dimensions:
                if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-7):
                    raise ValueError(f"constraint datum mismatch in state {i}: {a} vs {b}")
                result["dimensions"] += 1
                result["max_abs_error"] = max(result["max_abs_error"], abs(a - b))
        if i and not case["solid_changed"]:
            if not any(
                relation[0] in dimensions and abs(a - b) > 1e-8
                for relation, a, b in zip(
                    relations, cases[0]["datums"], case["datums"], strict=True
                )
            ):
                raise ValueError("unchanged solid requires a changed sketch dimension")
        result["relations"] += len(relations)
        result["states"] += 1
    if not result["dimensions"]:
        raise ValueError("no dimensional constraints verified")
    return result
