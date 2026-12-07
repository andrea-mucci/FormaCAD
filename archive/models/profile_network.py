"""Contrastive alignment of point and depth-hull distribution descriptors."""

import torch
from torch import nn
from torch.nn import functional


class Metric(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(2, 52))
        self.register_buffer("scale", torch.ones(2, 52))
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Linear(52, 48), nn.SiLU(), nn.Linear(48, 52)) for _ in range(2)
        )

    def standard(self, x, branch):
        return ((x - self.mean[branch]) / self.scale[branch]).clamp(-4, 4)

    def forward(self, x, branch):
        z = self.standard(x, branch)
        return x + 0.04 * torch.tanh(self.branches[branch](z))


def fit(data, steps=300):
    # [objects, poses, modalities, statistics]. All standardization is training-only.
    torch.manual_seed(18)
    model = Metric()
    model.mean.copy_(data.mean((0, 1)))
    model.scale.copy_(data.std((0, 1), unbiased=False).clamp_min(0.015))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
    n, r = data.shape[:2]
    for _ in range(steps):
        ids = torch.randperm(n)[:48]
        points, views = [model(data[ids, torch.randint(r, (len(ids),)), j], j) for j in (0, 1)]
        logits = -(points[:, None] - views).square().sum(-1) / 0.025
        targets = torch.arange(len(ids))
        loss = (
            functional.cross_entropy(logits, targets) + functional.cross_entropy(logits.T, targets)
        ) / 2
        loss = loss + 2 * (points - views).square().sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"F": "functional"})
