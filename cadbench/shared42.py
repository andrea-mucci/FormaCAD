"""A rendered proposal conditions the shared geometry, section and language editor."""

import argparse
import copy
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from scipy import ndimage
from torch import nn

from . import feedback41 as f, shared41 as s, shared42_data as data
from .organic16_mesh import check

q, j = s.m.q, f.j
PRIVATE = f.data.PRIVATE
SCHEMA = "formacad.private.shared42.v1"
ARMS = ("direct", "feedback")
capture = data.capture
# Nine continuous draft values, three counts, four cap cues,
# and two sets of 53 camera measurements.
WIDTH = 9 + 3 + 4 + 2 * 53


def cues(obs):
    """Approximate the visible top openings and any sampled internal horizontal floor."""
    mask, z = f.planes(obs)
    h, _ = f.levels(obs)
    top = mask[2] & (abs(z[2] - h) < 0.45)
    gaps = ndimage.binary_fill_holes(top) & ~top
    labels, n = ndimage.label(gaps)
    count = int((np.bincount(labels.ravel(), minlength=n + 1)[1:] >= 3).sum())
    heights = obs["points_mm"][:, 2]
    samples = heights[(obs["normals"][:, 2] > 0.99999) & (heights > 0.05 * h) & (heights < 0.4 * h)]
    return [
        count,
        len(samples) > 0,
        np.log1p(len(samples)),
        np.median(samples) / h if len(samples) else 0,
    ]


def descriptors(draft, obs, render=True):
    a = f.describe(obs)
    residual = a - f.describe(f.data.render(draft, obs)) if render else a
    x = np.asarray(
        [
            *j.continuous(draft),
            draft["channels"],
            draft["through"],
            draft["lobes"],
            *cues(obs),
            *a,
            *residual,
        ],
        np.float32,
    )
    check(x.shape == (WIDTH,) and np.isfinite(x).all(), "invalid camera evidence")
    return torch.from_numpy(x)


def inputs(x, arm):
    check(arm in ARMS, "unknown arm")
    return x if arm == "feedback" else torch.cat((x[..., :-53], x[..., -106:-53]), -1)


def decode(out):
    _, state, lobes, p = out
    return j.recipe(state[0].argmax().item(), lobes[0].argmax().item(), p[0].cpu().numpy())


@torch.inference_mode()
def evidence(parent, obs, render=True):
    x, t, _, _ = data.d.encode(obs)
    planes = s.m.base.evidence(parent.field(torch.from_numpy(x)[None]).sigmoid())
    t = torch.from_numpy(t)[None]
    tokens = parent.bridge(t, planes)[0]
    draft = decode(parent.editor(tokens, torch.zeros((1, q.m.LENGTH), dtype=torch.long)))
    return dict(t=t, planes=planes, features=descriptors(draft, obs, render)[None])


class Shared(nn.Module):
    """Reuse the frozen draft, then train all heads against one feedback-aware representation."""

    def __init__(self, parent, arm):
        super().__init__()
        check(arm in ARMS, "unknown arm")
        self.arm = arm
        self.model = copy.deepcopy(parent)
        # The second pass reuses the first pass field evidence. Keep one frozen
        # copy of that encoder and remove the obsolete absolute dimension head.
        del self.model.field
        editor = self.model.editor
        n = len(j.STATES) + 6
        head = nn.Linear(editor.geometry.in_features, n)
        with torch.no_grad():
            head.weight.copy_(editor.geometry.weight[:n])
            head.bias.copy_(editor.geometry.bias[:n])
        editor.geometry = head
        self.parent = parent.requires_grad_(False).eval()
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.inject = nn.Sequential(
            nn.Linear(WIDTH, 128), nn.SiLU(), nn.Linear(128, 3 * (j.WIDTH - 1))
        )
        d = parent.editor.pos.shape[-1]
        self.delta = nn.Sequential(nn.Linear(4 * d, 128), nn.SiLU(), nn.Linear(128, len(j.RANGES)))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def condition(self, t, planes, features):
        obs, maps, state = self.model.bridge(t, planes)
        x = ((inputs(features, self.arm) - self.center) / self.scale).clamp(-6, 6)
        extra = self.inject(x).reshape(-1, 3, j.WIDTH - 1)
        spatial = torch.cat((obs[:, 8:, :1], obs[:, 8:, 1:] + extra), 2)
        return torch.cat((obs[:, :8], spatial), 1), maps, state

    def edit(self, obs, words, draft):
        editor = self.model.editor
        z = editor.encode(obs, words)
        state, lobes = editor.geometry(z[:, 0]).split((len(j.STATES), 6), 1)
        delta = self.delta(torch.cat((z[:, 0], z[:, 9:12].flatten(1)), 1))
        return editor.action(z[:, j.NOBS + 1]), state, lobes, (draft + delta).clamp(0, 1)

    def forward(self, t, planes, features, words):
        obs, maps, state = self.condition(t, planes, features)
        return self.edit(obs, words, features[:, :9]), maps, state


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    check(
        obj.get("schema") == SCHEMA
        and all(obj.get(k) == v for k, v in PRIVATE.items())
        and obj["vocab"] == q.m.VOCAB
        and tuple(obj["actions"]) == q.m.ACTIONS,
        "incompatible or unrestricted checkpoint",
    )
    net = Shared(s.m.Shared("large"), obj["arm"])
    net.load_state_dict(obj["weights"])
    check(
        all(torch.isfinite(p).all() for p in net.state_dict().values()) and (net.scale > 0).all(),
        "bad weights",
    )
    return net.eval()


@torch.inference_mode()
def infer(net, obs, instruction=""):
    a = evidence(net.parent, obs, net.arm == "feedback")
    words = q.m.tokens(instruction) if instruction else [0] * q.m.LENGTH
    out, maps, _ = net(**a, words=torch.tensor([words]))
    recipe = decode(out)
    through, channels = (3 * a["planes"][0, -2:, 0, 0]).round().long().tolist()
    conflict = (channels, through) != (recipe["channels"], recipe["through"])
    value = q.m.ASK
    intent = None
    if not conflict and 1 not in words and any(words):
        intent = q.m.ACTIONS[out[0].argmax().item()]
        value = q.m.target(out[0].argmax().item(), channels, through)
    return dict(
        recipe=recipe,
        intent=intent,
        section_conflict=conflict,
        section_counts=[channels, through],
        state_probabilities=out[1][0].softmax(0).tolist(),
        status="ask" if value == q.m.ASK else "proposal",
        proposed_through=None if value == q.m.ASK else value,
    ), maps.sigmoid()[0].numpy()


def predict(net, obs):
    return infer(net, obs)[0]["recipe"]


def generate(weights, observations, output, instruction="", step=False):
    check(not output.exists(), "choose a fresh destination")
    before = [s.digest(p) for p in (weights, observations)]
    net = load(weights)
    with np.load(observations, allow_pickle=False) as a:
        obs = {
            k: a[k] for k in ("points_mm", "normals", "depth_mm", "mask", "center_mm", "pitch_mm")
        }
    review, maps = infer(net, obs, instruction)
    recipe = review["recipe"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "draft"
        stage.mkdir()
        meta, arrays = f.organic28.sample(recipe)
        f.organic28.export(recipe, stage / "part.stl")
        np.savez_compressed(stage / "observations.npz", **arrays)
        np.savez_compressed(
            stage / "sections.npz", probability_bottom_top_xy=maps, advisory_only=True
        )
        f.organic16.write(
            stage / "record.json",
            dict(
                recipe=recipe,
                origin="shared42_estimate",
                mesh=meta,
                review_required=True,
                refined=False,
            ),
        )
        if step:
            from . import multi29_step

            multi29_step.export(recipe, meta, stage / "part.step")
        review.update(
            **PRIVATE,
            review_required=True,
            weights=before[0],
            capture=before[1],
            arm=net.arm,
            states=j.STATES,
            floor_review=f.floor_review(recipe, obs),
            artifacts=s.m.base.artifacts(stage),
        )
        check(before == [s.digest(p) for p in (weights, observations)], "changed input")
        f.organic16.write(stage / "review.json", review)
        stage.rename(output)
    return review


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "observations", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--instruction", default="")
    p.add_argument("--step", action="store_true")
    print(generate(**vars(p.parse_args()))["status"])
