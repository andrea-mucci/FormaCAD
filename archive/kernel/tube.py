"""Infer editable, tilted, variable elliptical tubes from registered surface samples."""

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from torch import nn

import formacad.solvers.channel_repair as channel_repair_module
import formacad.data.sweep_examples as sweep_examples_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.tube30.v1"


def model():
    return nn.Sequential(
        nn.Linear(18, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 4)
    )


def gap(a):
    x = np.sort(a % (2 * np.pi))
    gaps = np.diff(np.r_[x, x[0] + 2 * np.pi])
    i = gaps.argmax()
    if gaps[i] < 0.24:
        return 0.0, 2 * np.pi
    return x[(i + 1) % len(x)], 2 * np.pi - gaps[i]


def frame(points, normals):
    p = np.asarray(points, float)
    n = np.asarray(normals, float)
    check(
        p.ndim == 2
        and p.shape == n.shape
        and p.shape[1] == 3
        and 256 <= len(p) <= 65536
        and np.isfinite([p, n]).all()
        and (np.linalg.norm(n, axis=1) > 0).all(),
        "invalid surface samples",
    )
    origin = p.mean(0)
    scale = np.ptp(p, axis=0).max()
    check(1e-5 < scale < 1e5, "invalid extent")
    p = (p - origin) / scale
    axis = np.linalg.eigh(p.T @ p)[1][:, 0]
    # Planar caps, when visible, constrain the axis and the center far
    # better than principal directions on short, strongly bent arcs.
    directions, ids, counts = np.unique(
        np.round(channel_repair_module.unit(n), 5), axis=0, return_inverse=True, return_counts=True
    )
    caps = counts.argsort()[-2:]
    planes = None
    if len(caps) == 2 and min(counts[caps]) >= 8:
        d = directions[caps]
        cross = np.cross(*d)
        if np.linalg.norm(cross) > 0.07:
            axis = channel_repair_module.unit(cross)
            planes = d, np.array([np.median(p[ids == i] @ v) for i, v in zip(caps, d)])
    x = channel_repair_module.unit(np.cross(axis, np.eye(3)[np.abs(axis).argmin()]))
    basis = np.column_stack((x, np.cross(axis, x), axis))
    xy = p @ basis[:, :2]
    c = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(p))], (xy**2).sum(1), rcond=None)[0][:2]
    if planes is not None:
        c = np.linalg.solve(planes[0] @ basis[:, :2], planes[1])
    center = basis[:, :2] @ c
    radius = np.median(np.linalg.norm(xy - c, axis=1))
    check(0.08 < radius < 1.5, "unsupported radial frame")
    return origin + scale * center, scale * radius, basis, (p - center) @ basis / radius


def features(q):
    """One row per frequency. Column 14 is axial amplitude for the geometric control."""
    x, y, z = q.T
    a = np.arctan2(y, x)
    r = np.hypot(x, y) - 1
    start, extent = gap(a)
    t = (a - start) % (2 * np.pi)
    rows = []
    for w in range(1, 7):
        s, c = np.sin(w * a), np.cos(w * a)
        basis = np.column_stack([np.ones(len(x)), s, c])
        coef = np.linalg.lstsq(basis, np.c_[r, z], rcond=None)[0]
        err = np.c_[r, z] - basis @ coef
        width = np.linalg.norm(err, axis=1)
        mod = np.linalg.lstsq(basis, width, rcond=None)[0]
        rows.append(
            [
                *coef.ravel(),
                *mod,
                *err.std(0),
                r.std(),
                z.std(),
                extent / 6.28,
                np.hypot(*coef[1:, 1]),
                np.hypot(*coef[1:, 0]),
                np.hypot(*mod[1:]),
                np.mean(t < 0.02),
            ]
        )
    return np.array(rows)


def train(path, count=768):
    check(count >= 16, "too few examples")
    torch.manual_seed(30)
    xs, ys = [], []
    for i in range(count):
        r = sweep_examples_module.recipe(i)
        # Sampling is independent of the evaluation point sampler.
        p, n = channel_repair_module.sample(sweep_examples_module.mesh(r), 2048)
        try:
            q = frame(p, n)[-1]
        except ValueError:
            continue
        xs.append(features(q))
        ys.append([r["waves"] - 1, r["thickness_ratio"], r["aspect"], r["taper"]])
    x = torch.tensor(np.stack(xs), dtype=torch.float32)
    y = torch.tensor(ys)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(70):
        for ix in torch.randperm(len(x)).split(64):
            out = net(x[ix] * 10)
            label = y[ix, 0].long()
            dims = out[torch.arange(len(ix)), label, 1:].sigmoid()
            target = (y[ix, 1:] - torch.tensor([0.03, 0.5, 0])) / torch.tensor([0.18, 1.1, 0.4])
            loss = nn.functional.cross_entropy(out[:, :, 0], label) + 4 * nn.functional.mse_loss(
                dims, target
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(net.state_dict(), f)
    return dict(training=len(x), parameters=sum(p.numel() for p in net.parameters()))


def load(path):
    net = model()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    check(all(torch.isfinite(v).all() for v in net.parameters()), "nonfinite tube weights")
    return net.eval()


def infer(points, normals, net):
    """Rank two hypotheses without target geometry. Passing None selects the control."""
    center, scale, basis, q = frame(points, normals)
    feats = features(q)
    if net is None:
        order = np.argsort(-feats[:, 14])
    else:
        with torch.no_grad():
            out = net(torch.tensor(feats, dtype=torch.float32) * 10)
            order = out[:, 0].argsort(descending=True).numpy()
    best = None
    for k in order[:2]:
        w = int(k) + 1
        f = feats[k]
        dims = (
            [0.10, 1.0, 0.15]
            if net is None
            else [0.03, 0.5, 0] + np.array([0.18, 1.1, 0.4]) * out[k, 1:].sigmoid().numpy()
        )
        phase = np.arctan2(-f[3], f[5])
        initial = np.r_[np.zeros(5), 1.0, max(0.01, min(0.28, f[14])), phase, dims]

        def transform(v, p):
            rot = Rotation.from_rotvec([v[3], v[4], 0]).as_matrix()
            return (p - v[:3]) @ rot, rot

        def residual(v):
            x, y, z = transform(v, q[:: max(1, len(q) // 1024)])[0].T
            radius, bend, phi, width, aspect, taper = v[5:]
            a = w * np.arctan2(y, x) + phi
            dx = np.hypot(x, y) - radius * (1 + 0.4 * bend * np.sin(a))
            dz = (z - radius * bend * np.cos(a)) / aspect
            return np.hypot(dx, dz) - radius * width * (1 + taper * np.sin(a))

        bounds = (
            [-1] * 5 + [0.5, 0, -10, 0.015, 0.45, 0],
            [1] * 5 + [1.7, 0.29, 10, 0.245, 1.9, 0.39],
        )
        sol = least_squares(
            residual, initial, bounds=bounds, loss="soft_l1", f_scale=0.006, max_nfev=60
        )
        v = sol.x
        error = float(np.median(abs(sol.fun)) / (v[5] * v[8]))
        if best is None or error < best[0]:
            p, rot = transform(v, q)
            start, extent = gap(np.arctan2(p[:, 1], p[:, 0]))
            orientation = basis @ rot @ Rotation.from_euler("z", start).as_matrix()
            recipe = dict(
                schema=SCHEMA,
                center_mm=(center + scale * (basis @ v[:3])).tolist(),
                radius_mm=scale * v[5],
                bend=v[6],
                phase=v[7] + w * start,
                thickness_ratio=v[8],
                aspect=v[9],
                taper=v[10],
                waves=w,
                angle_deg=np.rad2deg(extent),
                rotation=Rotation.from_matrix(orientation).as_rotvec().tolist(),
            )
            best = error, recipe
    return best


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"repair29": "channel_repair_module", "sweeps29": "sweep_examples_module"}
)
