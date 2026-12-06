"""Fresh paired registration stress test. Emit only aggregate measurements."""

import math
from formacad.data import axial_examples, metrology_panel, opposing
from formacad.eval import axial_confirmation
from formacad.inspect import alignment
from formacad.kernel.section_loft import tessellate


def panel():
    seen = {
        axial_examples.identity(p) for split in metrology_panel.frozen().values() for _, p in split
    }
    seen.update(axial_examples.identity(metrology_panel.recipe(4580000 + i)) for i in range(64))
    seen.update(
        axial_examples.identity(axial_examples.recipe(s, i))
        for s, n in axial_examples.COUNTS.items()
        for i in range(n)
    )
    seen.update(map(axial_examples.identity, axial_confirmation.registry()))
    result = {}
    for split, start, n in [("calibration", 4601000, 96), ("confirmation", 4602000, 128)]:
        result[split] = []
        for seed in range(start, start + n):
            truth = metrology_panel.recipe(seed)
            key = axial_examples.identity(truth)
            if key in seen:
                raise ValueError("repeated geometry")
            seen.add(key)
            result[split].append((seed + 100000, truth))
    return result


def calibrate(cases):
    scores = []
    for seed, truth in cases:
        tri = tessellate(axial_confirmation.reference(truth))
        obs = opposing.capture_triangles(tri, seed)[1]
        scores.append(alignment.diagnostics(obs)["score"])
    rank = math.ceil(0.95 * (len(scores) + 1))
    return sorted(scores)[rank - 1]


def frozen():
    cases = panel()
    if (
        axial_confirmation.digest(cases)
        != "18c4266c3b5b5f5550a4b2ab2a8dcf25f801a03d75c03cdf22ca73aa6f03cac2"
    ):
        raise ValueError("changed alignment study")
    return cases


def missing(obs, index):
    # One absent view, cycling over all six directions.
    prefix = "negative_" if index >= 3 else ""
    changed = dict(obs)
    for key in (prefix + "mask", prefix + "depth_mm"):
        changed[key] = obs[key].copy()
        changed[key][index % 3] = 0
    return changed


def evaluate(record):
    from formacad.eval import axial
    from formacad.inspect import uncertainty
    from formacad.solvers import measured_stock

    if record["views"] != 6:
        raise ValueError("expected original six-view calibration")
    cases = frozen()
    limit = calibrate(cases["calibration"])
    if limit != alignment.LIMIT:
        raise ValueError("changed calibration")
    rows = {
        key: dict(attempts=0, retained=0, unfiltered_covered=0, retained_covered=0)
        for key in ("aligned", "shifted", "missing")
    }
    for i, (seed, truth) in enumerate(cases["confirmation"]):
        tri = tessellate(axial_confirmation.reference(truth))
        obs = opposing.capture_triangles(tri, seed)[1]
        shifted = opposing.capture_triangles(tri, seed, rear_registration_error=True)[1]
        for arm, rays in [("aligned", obs), ("shifted", shifted), ("missing", missing(obs, i % 6))]:
            row = rows[arm]
            row["attempts"] += 1
            accepted = alignment.screen(rays)["status"] == "consistent"
            proposal = axial.attempt(lambda: measured_stock.predict_solver(rays))
            intervals = uncertainty.assess(record["calibration"], proposal)
            covered = uncertainty.covers(intervals, truth)
            row["retained"] += int(accepted)
            row["unfiltered_covered"] += int(covered)
            row["retained_covered"] += int(accepted and covered)
    return dict(
        stage="after solver", calibration_count=len(cases["calibration"]), limit=limit, arms=rows
    )


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    try:
        result = evaluate(json.loads(parser.parse_args().calibration.read_text()))
    except Exception:
        raise SystemExit("Alignment replay failed. Check calibration and environment.") from None
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
