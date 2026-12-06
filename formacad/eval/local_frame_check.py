"""Fresh standalone-part check. Count candidates before mandatory operator confirmation."""

import argparse
import json
from pathlib import Path

from formacad.data import axial_examples, metrology_panel, opposing
from formacad.eval import axial, axial_confirmation, metrology
from formacad.inspect import uncertainty
from formacad.kernel import compound_stock
from formacad.kernel.section_loft import tessellate
from formacad.solvers import measured_stock


def candidate(obs, calibration):
    proposal = axial.attempt(lambda: measured_stock.predict_solver(obs))
    local = uncertainty.local_frame(uncertainty.assess(calibration, proposal))
    return local["program"] if local["decision"] == "review" else None


def run(record):
    if record["views"] != 6:
        raise ValueError("expected six views")
    panel = metrology_panel.frozen()
    seen = {axial_examples.identity(p) for split in panel.values() for _, p in split}
    seen.update(
        axial_examples.identity(axial_examples.recipe(s, i))
        for s, n in axial_examples.COUNTS.items()
        for i in range(n)
    )
    seen.update(map(axial_examples.identity, axial_confirmation.registry()))
    result = dict(
        supported=64, candidates=0, joint_local_pass=0, unsupported=72, wrong_candidates=0
    )
    for i in range(64):
        truth = metrology_panel.recipe(4580000 + i)
        key = axial_examples.identity(truth)
        if key in seen:
            raise ValueError("duplicate geometry")
        seen.add(key)
        obs = metrology.observe(4590000 + i, truth)[1]
        proposal = candidate(obs, record["calibration"])
        if proposal is not None:
            result["candidates"] += 1
            score = metrology.score(obs, proposal, dict(truth, center=[0.0, 0.0, 0.0]))
            result["joint_local_pass"] += int(
                bool(score and score["operations"] and max(score["errors"][:5]) <= axial.LIMIT)
            )
    for i in range(72):
        shape = compound_stock.build(compound_stock.example(i))
        obs = opposing.capture_triangles(tessellate(shape), 4510000 + i)[1]
        result["wrong_candidates"] += int(candidate(obs, record["calibration"]) is not None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    print(json.dumps(run(json.loads((parser.parse_args().panel / "solver-6.json").read_text()))))
