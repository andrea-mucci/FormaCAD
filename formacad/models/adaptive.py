"""Learn separate per-plane reliability weights for region and hole evidence."""

import torch
from torch import nn
from torch.nn import functional

import formacad.data.observations as observations_module
import formacad.inspect.topology as topology_module
import formacad.models.topology_encoder as topology_encoder_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.adaptive25.v1"
SOURCES = ("points", "large_points", "views", "history", "reset")


def direct(x, minimum=False):
    if minimum:
        counts = (x[..., [5, 12]] * 3).round().long().clamp(0, 3)
    else:
        counts = torch.stack([(x[..., i : i + 4] > 0).sum(-1).clamp_max(3) for i in (0, 7)], -1)
    return functional.one_hot(counts, 4).float()


class Attention(nn.Module):
    """Each count attends to five estimates using local and whole-part evidence."""

    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(
            nn.Linear(2 * topology_module.WIDTH * 2 + 2 + len(SOURCES) * 8, 48),
            nn.GELU(),
            nn.Linear(48, 32),
        )
        self.key = nn.Sequential(nn.Linear(4 + len(SOURCES), 16), nn.GELU(), nn.Linear(16, 16))

    def forward(self, x, present, values):
        b = len(x)
        local = x.transpose(1, 2).flatten(2)
        context = local.mean(1, keepdim=True).expand_as(local)
        valid = present[:, [0, 0, 1, 0, 0]].clone()
        valid[:, 3:] = True
        values = torch.where(valid[:, None, None, :, None], values, 0.0)
        q = self.query(
            torch.cat(
                (local, context, present[:, None].expand(-1, 8, -1).float(), values.flatten(2)), 2
            )
        ).reshape(b, 8, 2, 1, 16)
        identity = torch.eye(len(SOURCES), device=x.device).expand(*values.shape[:-1], -1)
        k = self.key(torch.cat((identity, values), -1))
        logits = (q * k).sum(-1) / 4
        weights = logits.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1)
        probs = (weights[..., None] * values).sum(-2)
        return probs, weights


class Model(topology_encoder_module.Model):
    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        self.attention25 = Attention()
        self.size = "adaptive25"

    def evidence(self, x, present):
        check(
            x.shape[1:] == (2, 8, topology_module.WIDTH)
            and present.shape == (len(x), 2)
            and present.dtype == torch.bool
            and present.any(1).all().item(),
            "invalid section inputs",
        )
        x = torch.where(present[:, :, None, None], x, 0.0)
        check(torch.isfinite(x).all().item(), "invalid observations")
        history = super().sections(x, present).softmax(-1)
        reset = super().sections(x, present, feedback=False).softmax(-1)
        values = torch.stack(
            (direct(x[:, 0]), direct(x[:, 0], True), direct(x[:, 1]), history, reset), -2
        )
        return x, present, values

    def explain(self, x, present):
        return self.attention25(*self.evidence(x, present))

    def sections(self, x, present):
        probs, _ = self.explain(x, present)
        return probs.clamp_min(1e-12).log()


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(
        state.get("schema") == SCHEMA and state.get("sources") == SOURCES,
        "invalid adaptive checkpoint",
    )
    model = Model()
    model.load_state_dict(state["model"])
    return model.eval()


def predict_registered(model, arrays, modalities=topology_module.MODES):
    return topology_encoder_module.decode(model, observations_module.features(arrays), modalities)


def predict(model, triangles, modalities=topology_module.MODES):
    return topology_encoder_module.decode(model, topology_module.observe(triangles), modalities)


@torch.inference_mode()
def explain_registered(model, arrays):
    x = torch.from_numpy(observations_module.features(arrays))[None]
    probs, weights = model.explain(x, torch.ones(1, 2, dtype=torch.bool))
    return dict(
        sources=list(SOURCES), predicted=probs[0].argmax(-1).tolist(), weights=weights[0].tolist()
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "observations23": "observations_module",
        "top": "topology_module",
        "parent": "topology_encoder_module",
    },
)
