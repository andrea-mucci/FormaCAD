"""Tensor version of the full-view Fusion input for dense, registered synthetic captures."""

import formacad.data.observations as observations_module
import torch
from torch.nn import functional

import formacad.data.fusion_examples as fusion_examples_module
from formacad.data.mesh_io import check


def features(points, normals, front, q):
    """Use float64 to preserve tangent signs and nearest-neighbour ordering before casting."""
    check(
        len(points) >= 20 and points.dtype == normals.dtype == q.dtype == torch.float64,
        "expected at least twenty double precision samples",
    )
    # This path only processes generated captures with 512 continuous jittered points.
    # Split the query grid so the pairwise distance matrix stays bounded.
    d, idx = torch.cdist(q, points).topk(20, largest=False)
    n = normals[idx]
    r = ((q[:, None] - points[idx]) * n).sum(-1)
    values = [(r[:, :5] <= 0).double().mean(1), d[:, 0], r[:, 0]]
    for k in (5, 12):
        w = 1 / (0.0001 + d[:, :k].square())
        w = w / w.sum(1, keepdim=True)
        v = r[:, :k]
        mean = (w * v).sum(1)
        values.extend(
            [
                mean,
                (w * (v - mean[:, None]).square()).sum(1).sqrt(),
                (w * (v <= 0)).sum(1),
                (w[..., None] * n[:, :k]).sum(1).norm(dim=1),
                d[:, k - 1],
            ]
        )
    alignment = (n * n[:, :1]).sum(-1)
    for group in (alignment > 0.75, alignment < -0.5):
        w = group / (0.0001 + d.square())
        w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
        mean = (w * r).sum(1)
        values.extend(
            [
                group.double().mean(1),
                d.masked_fill(~group, 1).amin(1),
                mean,
                (w * (r - mean[:, None]).square()).sum(1).sqrt(),
                (w * (r <= 0)).sum(1),
            ]
        )
    values.extend([r[:, 0] / (0.003 + d[:, 0]), r[:, :5].median(1).values])
    x = torch.stack(values, 1).float()
    x[:, [1, 2, 4, 5, 7, 9, 10, 12, 14, 15, 16, 19, 20, 21, 24]] *= 20
    rays = []
    for axis, a in enumerate(front):
        i, j = (q[:, [k for k in range(3) if k != axis]] * len(a)).long().T
        planes = torch.stack(
            (
                a,
                -functional.max_pool2d(-a[None], 3, 1, 1)[0],
                functional.max_pool2d(a[None], 3, 1, 1)[0],
            )
        )
        rays.append((planes[:, i, j].T - q[:, axis, None]).clamp(-0.25, 0.25) * 20)
    rays = torch.stack(rays, 1).float()
    z = rays[:, :, 0]
    ones = x.new_ones((len(x), 1))
    return torch.cat(
        (
            x[:, :13],
            (z >= 0).all(1, keepdim=True),
            z.abs().amin(1, keepdim=True),
            rays.sort(1).values.flatten(1),
            x[:, 13:],
            ones,
            rays.flatten(1),
            ones.expand(-1, 3),
        ),
        1,
    )


def encode(obs, device):
    p, n, front, _, _ = observations_module.frame(obs)
    check(20 <= len(p) <= 512, "accelerated path requires a small continuous point sample")

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float64)

    p, n, front = tensor(p), tensor(n), [tensor(a) for a in front]
    return torch.cat(
        [features(p, n, front, q) for q in tensor(fusion_examples_module.Q).split(8192)]
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"F": "functional", "data": "fusion_examples_module"})
