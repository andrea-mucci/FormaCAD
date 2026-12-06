"""Fixed, independent calibration and confirmation draws for paired view studies."""

import numpy as np

from formacad.data import axial_examples
from formacad.eval import axial_confirmation
from formacad.kernel.axial_program import validate

COUNTS = {"calibration": 96, "confirmation": 128}
STREAMS = {"calibration": 4501000, "confirmation": 4502000}


def recipe(seed):
    rng = np.random.default_rng(seed)
    cylinder, through = map(bool, rng.integers(2, size=2))
    width, length, height = rng.uniform([36, 36, 14], [108, 108, 80]).round(2).tolist()
    length = width if cylinder else length
    return validate(
        dict(
            solid="cylinder" if cylinder else "box",
            through=through,
            width=width,
            length=length,
            height=height,
            diameter=round(float(min(width, length) * rng.uniform(0.16, 0.64)), 2),
            depth=height if through else round(float(height * rng.uniform(0.18, 0.84)), 2),
            center=rng.uniform(-25, 25, 3).round(3).tolist(),
        )
    )


def panel():
    seen = {
        axial_examples.identity(axial_examples.recipe(split, i))
        for split, n in axial_examples.COUNTS.items()
        for i in range(n)
    }
    seen.update(map(axial_examples.identity, axial_confirmation.registry()))
    result = {}
    for split, n in COUNTS.items():
        result[split] = []
        for i in range(n):
            seed = STREAMS[split] + i
            program = recipe(seed)
            key = axial_examples.identity(program)
            if key in seen:
                raise ValueError("overlapping geometry")
            seen.add(key)
            result[split].append((seed + 100000, program))
    return result


def frozen():
    cases = panel()
    if (
        axial_confirmation.digest(cases)
        != "eb5e7c3b0200bb2498926f953617792a7e2e0f4bbd08d70688578cf564c97386"
    ):
        raise ValueError("changed metrology panel")
    return cases
