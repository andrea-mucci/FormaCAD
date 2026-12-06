"""Sensitivity of the fixed solver policy to an unmodelled rear rig offset."""

import argparse
import json
from pathlib import Path

from formacad.data import metrology_panel, opposing
from formacad.eval import axial, axial_confirmation, metrology
from formacad.kernel.section_loft import tessellate
from formacad.solvers import measured_stock


def challenge(record):
    if record["views"] != 6:
        raise ValueError("expected six-view calibration")
    cases = []
    truths = []
    for seed, truth in metrology_panel.frozen()["confirmation"]:
        tri = tessellate(axial_confirmation.reference(truth))
        obs = opposing.capture_triangles(tri, seed, rear_registration_error=True)[1]
        program = axial.attempt(lambda: measured_stock.predict_solver(obs))
        score = metrology.score(obs, program, truth)
        cases.append(dict(solver=program if score else None, scores=[dict(solver=score)]))
        truths.append(truth)
    scores = [c["scores"][0]["solver"] for c in cases]
    return dict(
        measured=sum(s is not None for s in scores),
        passed=sum(bool(s and s["passed"]) for s in scores),
        policy=metrology.policy(record["calibration"], cases, truths),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    folder = parser.parse_args().panel
    print(json.dumps(challenge(json.loads((folder / "solver-6.json").read_text()))))
