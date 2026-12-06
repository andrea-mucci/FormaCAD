"""Refine a shared draft, inspect its reopened STEP and hold unresolved proposals."""

import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.channel_step as channel_step_module
import formacad.data.fluted as fluted_module
import formacad.inspect.measurements as measurements_module
import formacad.solvers.metric_fit as metric_fit_module
import formacad.data.sources as sources_module
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

import formacad.inspect.connections as connections_module
import formacad.solvers.dimensions as dimensions_module
import formacad.data.observations as observations_module
import formacad.models.feedback_encoder as feedback_encoder_module
from formacad.data.mesh_io import check

FIELDS = ("points_mm", "normals", "depth_mm", "mask", "center_mm", "pitch_mm")


def read_capture(path):
    with np.load(path, allow_pickle=False) as f:
        obs = {k: f[k] for k in FIELDS}
    observations_module.frame(obs)
    return obs


def export(recipe, path):
    """Measure transfer independently from accuracy against any external reference."""
    meta, _ = fluted_module.sample(recipe)
    channel_step_module.export(recipe, meta, path)
    actual = channel_repair_module.reopen(path)
    measured = metric_fit_module.measure(actual)
    channels = connections_module.links(actual, measured)
    original = channel_step_module.build(recipe)
    nominal = metric_fit_module.measure(original)
    links = connections_module.links(original, nominal)
    transfer = metric_fit_module.compare(nominal, measured)
    paired = connections_module.decide(channels, connections_module.reference(links, 0.01))
    return dict(
        step=connections_module.digest(path),
        measured=measured,
        channels=channels,
        transfer=transfer,
        transfer_channels=paired,
        transfer_ok=metric_fit_module.passes(transfer, 0.01)
        and paired["status"] == "within_limits",
    )


def propose(net, obs, surface):
    import formacad.solvers.fluted_fit as fluted_fit_module
    import formacad.kernel.surfaces as surfaces_module

    solver = {"smooth": surfaces_module, "faceted": fluted_fit_module}[surface]

    neural = feedback_encoder_module.infer(net, obs)[0]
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
        checks["dimensions"] = measurements_module.evaluate(shape, limits)
    if channels is not None:
        checks["channels"] = connections_module.decide(geometry["channels"], channels)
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
    dimensions_module.validate(locks["values_mm"], locks["tolerance_mm"])
    return dimensions_module.constrain(recipe, locks["values_mm"])


def lock_errors(measured, locks):
    observed = dimensions_module.values(measured)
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
        return {k: connections_module.digest(v) for k, v in paths.items() if v is not None}

    before = hashes()

    def read(p):
        return json.loads(p.read_text(), object_pairs_hook=sources_module.unique) if p else None

    limits, links = read(drawing), read(channels)
    check(
        all(
            type(obj) is dict for p, obj in ((drawing, limits), (channels, links)) if p is not None
        ),
        "expected a drawing object",
    )
    net = feedback_encoder_module.load(weights)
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
            channel_repair_module.reopen(path) if limits else None,
        )
        if decision["retained"]:
            record = stage / "record.json"
            sources_module.write(
                record, dict(recipe=recipe, origin="reconstruct42", review_required=True)
            )
            decision["record"] = connections_module.digest(record)
        else:
            path.unlink()
        check(before == hashes(), "changed inputs")
        report = dict(
            **feedback_encoder_module.PRIVATE,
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
        sources_module.write(stage / "review.json", report)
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


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "c": "connections_module",
        "dimensions40": "dimensions_module",
        "observations23": "observations_module",
        "s": "feedback_encoder_module",
    },
)
