"""Test whether the single-cut review policy notices unsupported multi-cut stock."""

import argparse
import json
from pathlib import Path

from formacad.data import opposing
from formacad.eval import axial
from formacad.inspect import uncertainty
from formacad.kernel import compound_stock
from formacad.kernel.section_loft import tessellate
from formacad.solvers import measured_stock


def challenge(records, count=72):
    result = {v: dict(attempts=count, no_fit=0, asks_with_fit=0, wrong_review=0) for v in (3, 6)}
    for v in result:
        if records[v]["views"] != v:
            raise ValueError("wrong calibration")
    for index in range(count):
        shape = compound_stock.build(compound_stock.example(index))
        pair = opposing.capture_triangles(tessellate(shape), 4510000 + index)
        for v, obs in zip((3, 6), pair, strict=True):
            prediction = axial.attempt(lambda: measured_stock.predict_solver(obs))
            review = uncertainty.assess(records[v]["calibration"], prediction)
            if prediction is None:
                result[v]["no_fit"] += 1
            elif review["decision"] == "ask":
                result[v]["asks_with_fit"] += 1
            else:
                # The output language cannot express these three off-axis cuts.
                result[v]["wrong_review"] += 1
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    folder = parser.parse_args().panel
    records = {v: json.loads((folder / f"solver-{v}.json").read_text()) for v in (3, 6)}
    print(json.dumps(challenge(records)))
