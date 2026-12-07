"""Small corrections to a frozen occupancy field. Never decodes CAD programs."""

from collections import Counter

import torch
from torch import nn


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = nn.Sequential(
            nn.Conv2d(8, 12, 3, padding=1), nn.SiLU(), nn.Conv2d(12, 2, 3, padding=1)
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, planes):
        return torch.logit(planes[:, :2], eps=1e-4) + self.delta(planes)


def weights(groups, balanced):
    """Mean-one weights for equal mesh or equal creator loss over a full epoch."""
    counts = Counter(groups)
    if not counts or type(balanced) is not bool:
        raise ValueError("expected nonempty creator groups and explicit weighting")
    return torch.tensor(
        [len(groups) / (len(counts) * counts[g]) if balanced else 1.0 for g in groups]
    )


def fit(planes, targets, groups, seed, balanced):
    """Each mesh has the same number of views. Both arms see the same shuffled batches."""
    torch.manual_seed(seed)
    net = Residual().to(planes.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    batch_weights = weights(groups, balanced).to(planes.device)
    if len(batch_weights) != len(planes) or targets.shape != planes[:, :2].shape:
        raise ValueError("unpaired inputs")
    for _ in range(20):
        for indices in torch.randperm(len(planes)).split(32):
            logits = net(planes[indices])
            truth = targets[indices]
            prob = logits.sigmoid()
            overlap = (prob * truth).sum((-2, -1))
            union = (prob + truth - prob * truth).sum((-2, -1))
            loss = (
                nn.functional.binary_cross_entropy_with_logits(
                    logits, truth, reduction="none"
                ).mean((1, 2, 3))
                + 1
                - (overlap / union.clamp_min(1)).mean(1)
            )
            optimizer.zero_grad()
            (loss * batch_weights[indices]).mean().backward()
            optimizer.step()
    return net.eval()
