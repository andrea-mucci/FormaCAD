"""Fit continuous dimensions against registered depth, keeping the draft topology fixed."""

import formacad.models.channel_encoder as channel_encoder_module
import formacad.data.feedback_examples as feedback_examples_module
import numpy as np

import formacad.models.feedback as feedback_module
from formacad.data.mesh_io import check


def mismatch(observed, rendered, pitch):
    """Charge two pixels for a missing ray. Clip depth errors to the same penalty."""
    a, z = observed
    b, q = rendered
    loss = np.where(a & b, np.minimum(np.abs(z - q) / pitch, 2.0), 2.0 * (a ^ b))
    return float(loss.sum() / (a | b).sum())


def anchored(recipe, obs):
    h, floor = feedback_module.levels(obs)
    result = dict(recipe, height_mm=h)
    if 0.05 * h <= floor <= 0.4 * h and recipe["through"] < recipe["channels"]:
        result["floor_fraction"] = floor / h
    return result


def refine(obs, draft, prediction, steps=7):
    """Damped finite differences on common visible rays, accepting only measured improvement."""
    check(0 <= steps <= 16, "invalid fit budget")
    check(
        all(draft[k] == prediction[k] for k in ("channels", "through", "lobes")),
        "changed discrete state",
    )
    measured = feedback_module.planes(obs)
    pitch = float(obs["pitch_mm"])
    check(np.isfinite(pitch) and pitch > 0, "invalid pitch")

    def evaluate(recipe):
        rendered = feedback_module.planes(feedback_examples_module.render(recipe, obs))
        return mismatch(measured, rendered, pitch), rendered

    initial, raw = evaluate(draft)
    best, view, r = initial, raw, draft
    trace = []
    for name, proposal in (("draft", draft), ("prediction", prediction)):
        candidate = anchored(proposal, obs)
        loss, image = evaluate(candidate)
        trace.append(dict(start=name, loss=loss))
        if loss < best:
            best, view, r = loss, image, candidate
    # Floor sampling affects facet levels even for through channels. When no floor
    # is observed, treat its position as a nuisance parameter of the faceted renderer.
    _, floor = feedback_module.levels(obs)
    keys = [
        k
        for k in channel_encoder_module.RANGES
        if k != "height_mm"
        and (k != "floor_fraction" or (not floor or r["through"] == r["channels"]))
    ]
    bounds = np.array([channel_encoder_module.RANGES[k] for k in keys], float)
    if r["channels"] > 1:
        bounds[keys.index("bore_fraction"), 1] = 0.25
    scale = np.ptp(bounds, axis=1)
    for step in range(steps):
        x = np.array([r[k] for k in keys])
        use = measured[0] & view[0]
        residual = measured[1] - view[1]
        jac = []
        for i, k in enumerate(keys):
            eps = 0.0004 if x[i] + 0.0004 * scale[i] <= bounds[i, 1] else -0.0004
            perturbed = dict(r)
            perturbed[k] = float(x[i] + eps * scale[i])
            image = feedback_module.planes(feedback_examples_module.render(perturbed, obs))
            dz = image[1] - view[1]
            use &= image[0] & (np.abs(dz) < 0.25 * pitch)
            jac.append(dz / eps)
        if use.sum() < 64:
            break
        a = np.stack([v[use] for v in jac], axis=1)
        b = residual[use]
        # Downweight occlusion boundaries and outliers. Tighten with convergence.
        sigma = max(0.005, min(1.0, np.median(np.abs(b)) + pitch * 0.25 ** (step + 1)))
        w = 1 / np.sqrt(1 + (b / sigma) ** 2)
        lhs = a.T @ (w[:, None] * a)
        delta = np.linalg.solve(lhs + np.diag(np.diag(lhs) * 0.001 + 1.0), a.T @ (w * b))
        old = best
        for amount in (1.0, 0.5, 0.25):
            values = np.clip(x + amount * scale * delta, *bounds.T)
            candidate = dict(r, **dict(zip(keys, values.tolist(), strict=True)))
            loss, image = evaluate(candidate)
            if loss < best:
                best, view, r = loss, image, candidate
                break
        trace.append(dict(step=step, rays=int(use.sum()), loss=best))
        if old - best < 1e-7:
            break
    return r, dict(initial=initial, final=best, trace=trace)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"m": "feedback_module"})
