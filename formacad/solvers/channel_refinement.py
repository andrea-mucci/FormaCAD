"""Optional fitting of a registered fluted draft against oriented surface samples."""

import formacad.models.channel_edits as channel_edits_module
import numpy as np
from scipy.optimize import least_squares
from formacad.data.mesh_io import check


def refine(draft, arrays):
    """Keep predicted channel topology. Fit walls in the generator's coordinate frame."""
    p = np.asarray(arrays["points_mm"], float)
    normals = np.asarray(arrays["normals"], float)
    check(
        p.shape == normals.shape
        and p.ndim == 2
        and p.shape[1] == 3
        and len(p) > 0
        and np.isfinite(p).all()
        and np.isfinite(normals).all(),
        "bad oriented samples",
    )
    height = float(np.ptp(p[:, 2]))
    check(1 <= height <= 500 and abs(p[:, 2].min()) < 1e-4, "expect a registered base at zero")
    z = p[:, 2] / height
    wave = np.sin(np.pi * z)
    side = np.abs(normals[:, 2]) < 0.999
    outward = (p[:, :2] * normals[:, :2]).sum(1) > 0
    wall = np.flatnonzero(side & outward)
    check(len(wall) >= 80, "insufficient exterior samples")
    wall = wall[:: max(1, len(wall) // 500)]
    scale = draft["radius_mm"]

    def polar(v, idx):
        radius, aspect, waist, bend = v[:4]
        x = p[idx, 0] / radius - bend * wave[idx]
        y = p[idx, 1] / (radius * aspect)
        return np.hypot(x, y) / (1 + waist * wave[idx]), np.arctan2(y, x)

    # Robustly fit the mean shell before scoring integer frequencies and twist.
    start = [scale, draft["aspect"], draft["waist"], draft["bend"]]
    lo = [1, 0.6, -0.2, -0.4]
    hi = [500, 1.3, 0.2, 0.4]
    mean = least_squares(
        lambda v: polar(v, wall)[0] - 1,
        start,
        bounds=(lo, hi),
        loss="soft_l1",
        f_scale=0.06,
        max_nfev=30,
    ).x
    radial, theta = polar(mean, wall)
    rank = []
    for lobes in range(3, 11):
        twists = np.linspace(-1.2, 1.2, 25)
        phase = lobes * (theta[None] - twists[:, None] * z[wall])
        basis = np.cos(phase)
        amplitude = np.clip(
            (basis * np.clip(radial - 1, -0.16, 0.16)).sum(1)
            / np.maximum((basis * basis).sum(1), 1e-12),
            0.01,
            0.15,
        )
        err = np.abs(radial - 1 - amplitude[:, None] * basis)
        score = np.minimum(err, 0.12).mean(1)
        k = score.argmin()
        rank.append((score[k], lobes, [*mean, twists[k], amplitude[k]]))
    best = None
    for _, lobes, initial in sorted(rank)[:2]:

        def residual(v):
            radial, theta = polar(v, wall)
            return radial - 1 - v[5] * np.cos(lobes * (theta - v[4] * z[wall]))

        fit = least_squares(
            residual,
            initial,
            bounds=(lo + [-1.2, 0], hi + [1.2, 0.15]),
            loss="soft_l1",
            f_scale=0.009,
            max_nfev=32,
        )
        if best is None or fit.cost < best[0]:
            best = fit.cost, lobes, fit.x
    _, lobes, v = best
    out = dict(draft, height_mm=height, lobes=lobes)
    for key, value in zip(("radius_mm", "aspect", "waist", "bend", "twist", "flute"), v):
        out[key] = float(value)
    floor = z[(normals[:, 2] > 0.99999) & (z > 0.05) & (z < 0.4)]
    if len(floor) >= 2 and out["through"] < out["channels"]:
        out["floor_fraction"] = float(np.median(floor))
    radial, angle = polar(v, slice(None))
    inner = side & (radial < 0.72)
    if inner.sum() >= 8:
        n = out["channels"]
        xy = radial[inner] * np.exp(1j * (angle[inner] - v[4] * z[inner]))
        centers = (0 if n == 1 else 0.4) * np.exp(2j * np.pi * np.arange(n) / n)
        distances = np.abs(xy[:, None] - centers).min(1)
        out["bore_fraction"] = float(np.clip(np.median(distances), 0.05, 0.6 if n == 1 else 0.25))
    return out


def control(arrays):
    """Initialize at midpoint dimensions using only the Gen-29 observed-mouth rule."""
    import formacad.models.channel_encoder as channel_encoder_module
    import formacad.models.channel_edits as channel_edits_module

    mouths = channel_edits_module.features(arrays)[2:]
    n = max(1, int(mouths[:, 0].sum()))
    g = n - int((mouths[:, 6] >= 0.75).sum())
    return channel_encoder_module.recipe(
        channel_encoder_module.STATES.index((n, g)),
        2,
        np.full(len(channel_encoder_module.RANGES), 0.5),
    )


def benchmark(net, count):
    import torch
    import formacad.models.channel_encoder as channel_encoder_module
    import formacad.models.train_channel_encoder as train_channel_encoder_module
    import formacad.data.fluted as fluted_module

    check(1 <= count <= 64, "choose one to 64 designs")
    report = {}
    for name, start in (("familiar", 2900000), ("more_flutes", 3000000), ("novel", 3200000)):
        rows = []
        raw = []
        fitted = []
        baseline = []
        for i in range(count):
            r = fluted_module.design(start + i)
            if name != "familiar":
                r["lobes"] = 9 + i % 2
            _, arrays = fluted_module.sample(r)
            with torch.inference_mode():
                _, s, lobes, p = net(
                    channel_encoder_module.observe(arrays),
                    torch.zeros((1, channel_edits_module.LENGTH), dtype=torch.long),
                )
            draft = channel_encoder_module.recipe(
                s.argmax().item(), lobes.argmax().item(), p[0].numpy()
            )
            rows.append((None, r))
            raw.append(draft)
            fitted.append(refine(draft, arrays))
            baseline.append(refine(control(arrays), arrays))
        report[name] = dict(
            neural=train_channel_encoder_module.geometry(rows, raw),
            refined=train_channel_encoder_module.geometry(rows, fitted),
            observed_control=train_channel_encoder_module.geometry(rows, baseline),
        )
        print(name, report[name], flush=True)
    return report


if __name__ == "__main__":
    import argparse
    import json
    import os
    from pathlib import Path
    import torch
    from formacad.models.channel_encoder import load

    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    with args.output.open("x") as f:
        json.dump(benchmark(load(args.weights)[0], args.count), f, indent=2, allow_nan=False)
        f.write("\n")
