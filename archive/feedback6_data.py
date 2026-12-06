"""Collect geometry feedback on complete, editable pattern families through CadQuery/OCCT."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

from . import feedback6 as f, features4
from .hybrid_data import worker


def design(i, test):
    rng = random.Random((60000 if test else 50000) + i)
    nx, ny = (2, 2) if test else ((rng.choice([2, 3]), 1) if i % 2 else (1, rng.choice([2, 3])))
    circle = bool((i // 2) % 2)
    a = rng.randint(8, 18)
    b = a if circle else rng.randint(7, 16)
    t = rng.randint(7, 14)
    edge = [None, "top", "bottom", "vertical"][i // 4 % 4]
    size = round(t * rng.uniform(0.25, 0.86), 2)
    clearance = size if edge else 0
    p = dict(thickness=t)
    pitch = {}
    for axis, n, breadth, stock in [("x", nx, a, "width"), ("y", ny, b, "depth")]:
        step = rng.randint(breadth + 1, breadth + 24)
        left, right = [clearance + rng.randint(1, 27) for _ in range(2)]
        p[stock] = round(left + right + breadth + (n - 1) * step, 3)
        sign = rng.choice([-1, 1])
        p["f1_" + axis] = round(sign * (left + breadth / 2 - p[stock] / 2), 3)
        if n > 1:
            pitch[axis] = sign * step
    seed = dict(x="f1_x", y="f1_y", mirror="none", x_from="center", y_from="center")
    if circle:
        seed.update(kind="hole", diameter="f1_diameter")
        p["f1_diameter"] = a
    else:
        seed.update(kind="rectangle", length="f1_length", width="f1_width")
        p.update(f1_length=a, f1_width=b)
    request = dict(parameters=p, features=[seed], edits=[])
    if edge:
        p["finish_size"] = size
        request["finish"] = dict(
            kind=rng.choice(["fillet", "chamfer"]), edges=edge, size="finish_size"
        )
    spec = dict(pattern=dict(index=1, counts=dict(x=nx, y=ny), pitch=pitch))
    return features4.apply(dict(request=request, questions=[], bindings=[]), spec)["request"]


def outcome(r, edit):
    try:
        shape = f.oracle(r, edit)
    except ValueError as exc:
        if str(exc) != "reference volume or topology mismatch":
            raise
        return "volume_or_topology"
    except Exception as exc:
        # Only expected OCCT construction failures are negative labels.
        if type(exc).__module__.startswith("OCP") or "not done" in str(exc).lower():
            return "kernel_" + type(exc).__name__
        raise
    return "pass" if shape.Volume() > 0 else "nonpositive"


def collect(task):
    i, test = task
    r = design(i, test)
    if outcome(r, {}) != "pass":
        raise ValueError(f"Invalid seed {task}")
    trials = [dict(edit=e, outcome=outcome(r, e)) for e in f.trials(r)]
    return dict(split="grid_test" if test else "line_train", index=i, request=r, trials=trials)


def tasks():
    return [(i, test) for test, n in [(False, 128), (True, 36)] for i in range(n)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    with ProcessPoolExecutor(a.jobs, initializer=worker) as pool, a.output.open("x") as out:
        for row in pool.map(collect, tasks()):
            print(json.dumps(row, sort_keys=True), file=out, flush=True)
