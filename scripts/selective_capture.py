"""Noisy half-pitch exposures at requested positions in a fitted program."""

from functools import partial

import numpy as np
from scipy import ndimage

from formacad.kernel.axial_program import require
from scripts import equal_windows, fine_windows


def expose(mesh, frame, window, slot, *, seed, sigma, dropout, condition):
    """Match per-window noise across policies independently of request order.

    Each exposure covers exactly two 64 x 64 depth images. For eroded
    scans assume valid support beyond the detector boundary, so no extra
    halo rays enter the selective budget.
    """
    require(0 <= sigma <= 0.8 and 0 <= dropout < 1, "invalid exposure")
    require(condition in ("ordinary", "patch", "correlated", "eroded"), "unknown sensor")
    depth, mask, meta = equal_windows.render(mesh, frame, [window])
    rng = np.random.default_rng([64, 5, *seed, slot])
    pitch = float(frame["pitch_mm"])
    if condition == "eroded":
        clean = mask.copy()
        condition = "ordinary"
    else:
        clean = None
    fine_windows._expose(depth[0], mask[0], rng, pitch / 2, sigma, dropout, condition)
    if clean is not None:
        for valid, original in zip(mask[0], clean[0], strict=True):
            valid &= ndimage.binary_erosion(original, border_value=1)
        depth[~mask] = 0
    image = fine_windows._normalize(depth, mask, meta, pitch, samples_per_pixel=2)
    return equal_windows.Capture((window.index,), image, meta)


def simulator(mesh, obs, panel, seed, sigma, dropout):
    """Keep the triangulation and the sensor settings outside the decision path."""
    frame = dict(center_mm=obs["center_mm"], pitch_mm=float(obs["pitch_mm"]))
    condition = panel if panel in ("eroded", "patch", "correlated") else "ordinary"
    return partial(
        expose, mesh, frame, seed=seed, sigma=sigma, dropout=dropout, condition=condition
    )


def policies(native, windows, selected, acquire, models, *, controls):
    """Expose the selected window first. Other rays are exclusive to the blanket control."""
    require(selected is None or 0 <= selected < len(windows), "invalid rescan request")
    result = dict(native=native, selective=native)
    samples = {}
    if selected is not None:
        samples[selected] = acquire(windows[selected], selected)
        fine = equal_windows.predict(models["V5"], samples[selected])
        result["selective"] = {**native, **fine}
    if not controls:
        return result
    result["previous"] = native
    if selected is not None:
        try:
            old = equal_windows.predict(models["V4"], samples[selected])
            result["previous"] = {**native, **old}
        except (ValueError, RuntimeError, ArithmeticError):
            result["previous"] = None
    try:
        result["blanket"] = blanket(windows, samples, acquire, models["V5"])
    except (ValueError, RuntimeError, ArithmeticError):
        result["blanket"] = None
    return result


def blanket(windows, samples, acquire, model):
    if not windows:
        return {}
    for pos, window in enumerate(windows):
        if pos not in samples:
            samples[pos] = acquire(window, pos)
    full = equal_windows.Capture(
        tuple(w.index for w in windows),
        np.concatenate([samples[i].image for i in range(len(windows))]),
        np.concatenate([samples[i].meta for i in range(len(windows))]),
    )
    return equal_windows.predict(model, full)
