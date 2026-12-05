"""Execute fixed held-out edits on reconstructed observations and reopen STEP."""

import argparse
import os
from pathlib import Path
import numpy as np
import torch
from . import geometry21_data as data, loft19_eval, sections20, unified22 as u
from .organic16 import write

CASES = (
    (0, "I need a cup shaped interior", "cavity", 0.60),
    (1, "switch the floor state", "through", None),
    (2, "switch the floor state", "cavity", None),
    (1, "please plug every void", "solid", None),
    (2, "give the recess a floor", "cavity", None),
    (1, "I need a passage right through it", "through", None),
)


def run(weights, output, native=False):
    model = u.load(weights)
    output.mkdir(parents=True)
    rows = []
    for i, (index, text, target, scale) in enumerate(CASES):
        recipe, label, arrays = data.example(index, test=True)
        directory = output / f"case-{i}"
        directory.mkdir()
        np.savez_compressed(directory / "input.npz", **arrays)
        (directory / "instruction.txt").write_text(text)
        row = dict(index=index, target=target, scale=scale, correct=False, iou=0.0)
        rows.append(row)
        try:
            decision = u.execute(
                model,
                arrays,
                directory / "result",
                text=text,
                opening_scale=scale,
                native=native and i == 0,
            )
            row["action"] = decision["action"]
            if decision["action"] != "propose":
                continue
            row.update(
                step_reopened=decision["checks"]["step_reopened"],
                native_states=len(decision["checks"].get("native", [])),
                predicted=decision["target"],
            )
            edited = u.lang.revise(
                recipe,
                dict(
                    action="propose", source=label["operation"], target=target, opening_scale=scale
                ),
            )
            score = loft19_eval.compare(
                data.mesh(edited), {"prediction": sections20.world(directory / "result")}, 96
            )
            row.update(correct=target == decision["target"], iou=score["prediction"]["iou"])
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            row["failure"] = str(exc)[:160]
    write(
        output / "summary.json",
        dict(
            scope="Six fixed edits on three synthetic shapes. No source recipe supplied. One explicit opening scale. Reference applies the same edit semantics to the true recipe. Material overlap uses reopened STEP at resolution 96. Questions and failures score zero.",
            rows=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--native", action="store_true")
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
