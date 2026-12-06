"""Refine a shared draft, inspect its reopened STEP and hold unresolved proposals."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import channel42 as c, dimensions40, observations23, shared42 as s
from .organic16_mesh import check

FIELDS = ("points_mm", "normals", "depth_mm", "mask", "center_mm", "pitch_mm")


def read_capture(path):
    with np.load(path, allow_pickle=False) as f:
        obs = {k: f[k] for k in FIELDS}
    observations23.frame(obs)
    return obs


def export(recipe, path):
    """Measure transfer independently from accuracy against any external reference."""
    meta, _ = c.audit.organic28.sample(recipe)
    c.audit.multi29_step.export(recipe, meta, path)
    actual = c.audit.repair29.reopen(path)
    measured = c.audit.measure(actual)
    channels = c.links(actual, measured)
    original = c.audit.multi29_step.build(recipe)
    nominal = c.audit.measure(original)
    links = c.links(original, nominal)
    transfer = c.audit.compare(nominal, measured)
    paired = c.decide(channels, c.reference(links, 0.01))
    return dict(
        step=c.digest(path),
        measured=measured,
        channels=channels,
        transfer=transfer,
        transfer_channels=paired,
        transfer_ok=c.audit.passes(transfer, 0.01) and paired["status"] == "within_limits",
    )


def propose(net, obs, surface):
    from . import precision42, surface42

    solver = {"smooth": surface42, "faceted": precision42}[surface]

    neural = s.infer(net, obs)[0]
    recipe, fit = solver.refine(obs, neural["recipe"])
    return recipe, neural, fit


def questions(recipe, neural, fit):
    pending = list(fit["questions"])
    if [recipe["channels"], recipe["through"]] != neural["section_counts"]:
        pending.append("Confirm the opening and through counts against an independent section.")
    return pending


def screen(geometry, pending, limits=None, channels=None, shape=None):
    checks = {}
    if limits is not None:
        checks["dimensions"] = c.drawing.evaluate(shape, limits)
    if channels is not None:
        checks["channels"] = c.decide(geometry["channels"], channels)
    if not geometry["transfer_ok"]:
        status = "transfer_failed"
    elif ("dimensions" in checks and not checks["dimensions"]["passed"]) or (
        "channels" in checks and checks["channels"]["status"] != "within_limits"
    ):
        status = "drawing_hold"
    elif pending:
        status = "ask"
    else:
        status = "review"
    return dict(
        status=status,
        retained=status == "review",
        checks=checks,
        drawing_supplied=bool(checks),
        questions=pending,
    )


def constrain(recipe, locks):
    check(type(locks) is dict and set(locks) == {"values_mm", "tolerance_mm"}, "invalid locks")
    dimensions40.validate(locks["values_mm"], locks["tolerance_mm"])
    return dimensions40.constrain(recipe, locks["values_mm"])


def lock_errors(measured, locks):
    observed = dimensions40.values(measured)
    errors = {k: [x - v for x in observed[k]] for k, v in locks["values_mm"].items()}
    check(
        all(row and max(map(abs, row)) <= locks["tolerance_mm"] for row in errors.values()),
        "reopened STEP violates supplied locks",
    )
    return errors


def run(weights, observations, output, surface, drawing=None, channels=None, locks=None):
    check(not output.exists(), "choose a fresh output")
    paths = dict(
        weights=weights, capture=observations, drawing=drawing, channels=channels, locks=locks
    )

    def hashes():
        return {k: c.digest(v) for k, v in paths.items() if v is not None}

    before = hashes()

    def read(p):
        return json.loads(p.read_text(), object_pairs_hook=c.organic16.unique) if p else None

    limits, links = read(drawing), read(channels)
    check(
        all(
            type(obj) is dict for p, obj in ((drawing, limits), (channels, links)) if p is not None
        ),
        "expected a drawing object",
    )
    net = s.load(weights)
    recipe, neural, fit = propose(net, read_capture(observations), surface)
    before_locks = recipe
    targets = read(locks)
    if locks is not None:
        recipe = constrain(recipe, targets)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "review"
        stage.mkdir(mode=0o700)
        path = stage / "part.step"
        geometry = export(recipe, path)
        errors = lock_errors(geometry["measured"], targets) if targets else None
        decision = screen(
            geometry,
            questions(recipe, neural, fit),
            limits,
            links,
            c.audit.repair29.reopen(path) if limits else None,
        )
        if decision["retained"]:
            record = stage / "record.json"
            c.organic16.write(
                record, dict(recipe=recipe, origin="reconstruct42", review_required=True)
            )
            decision["record"] = c.digest(record)
        else:
            path.unlink()
        check(before == hashes(), "changed inputs")
        report = dict(
            **s.PRIVATE,
            review_required=True,
            arm=net.arm,
            surface=surface,
            before_locks=before_locks,
            locks=targets,
            lock_errors_mm=errors,
            inputs=before,
            neural=neural,
            fit=fit,
            recipe=recipe,
            geometry=geometry,
            **decision,
        )
        c.organic16.write(stage / "review.json", report)
        stage.rename(output)
    return decision


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "observations", "output", "drawing", "channels"):
        p.add_argument("--" + k, type=Path, required=k not in ("drawing", "channels"))
    p.add_argument("--surface", choices=("smooth", "faceted"), required=True)
    p.add_argument("--locks", type=Path)
    decision = run(**vars(p.parse_args()))
    print(json.dumps(decision, allow_nan=False))
    raise SystemExit(0 if decision["retained"] else 2)
