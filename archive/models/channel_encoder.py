"""Estimate an editable fluted recipe and propose reviewed channel edits."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

import formacad.models.channel_edits as channel_edits_module
import formacad.data.fluted as fluted_module
from formacad.data.mesh_io import check, depth_views

SCHEMA = "formacad.joint30.v1"
SIZES = {"small": (64, 3), "scaled": (192, 4)}
# Gen-31 uses the same checkpoint layout. Preserve the original benchmark grid.
ARCHITECTURES = {**SIZES, "wide": (256, 6)}
# Scale continuous targets by the generator ranges. A single bore can be wider.
RANGES = dict(
    radius_mm=(18, 49),
    height_mm=(24, 110),
    bore_fraction=(0.09, 0.59),
    floor_fraction=(0.08, 0.36),
    flute=(0.025, 0.14),
    twist=(-1.1, 1.1),
    waist=(-0.19, 0.19),
    bend=(-0.38, 0.38),
    aspect=(0.68, 1.24),
)
STATES = [(n, g) for n in range(1, 4) for g in range(n + 1)]
NOBS = 11
WIDTH = 130


def oblique(tri):
    """Three additional orthographic cameras in a fixed rotated frame."""
    rot = Rotation.from_euler("xyz", [35, -28, 43], degrees=True)
    rotated = tri @ rot.as_matrix().T
    lo, hi = rotated.min((0, 1)), rotated.max((0, 1))
    return depth_views(rotated, dict(center_mm=(lo + hi) / 2, extent_mm=hi - lo))


def features(arrays, extra):
    x = np.zeros((NOBS, WIDTH), np.float32)
    x[:5, :8] = channel_edits_module.features(arrays)
    for offset, (depth, mask, pitch) in enumerate(
        ((arrays["depth_mm"], arrays["mask"], arrays["pitch_mm"]), extra)
    ):
        depth, mask = np.asarray(depth), np.asarray(mask, bool)
        check(
            depth.shape == mask.shape == (3, 64, 64)
            and np.isfinite(depth).all()
            and mask.any((1, 2)).all()
            and np.ndim(pitch) == 0
            and np.isfinite(pitch)
            and pitch > 0,
            "invalid camera planes",
        )

        def pool(a):
            return a.reshape(3, 8, 8, 8, 8).mean((2, 4)).reshape(3, 64)

        rows = x[5 + offset * 3 : 8 + offset * 3]
        rows[:, 0] = 1
        rows[:, 1] = float(pitch) / 2
        rows[:, 2:66] = pool(mask)
        rows[:, 66:] = pool(np.where(mask, depth, 0)) / 50
    check(np.isfinite(x).all(), "nonfinite observation features")
    return x


def continuous(r):
    return [(r[k] - lo) / (hi - lo) for k, (lo, hi) in RANGES.items()]


def recipe(state, lobes, values):
    check(0 <= state < len(STATES) and 0 <= lobes < 6, "invalid shape class")
    n, g = STATES[state]
    check(len(values) == len(RANGES) and np.isfinite(values).all(), "bad shape prediction")
    r = dict(schema=fluted_module.SCHEMA, channels=n, through=g, lobes=lobes + 3)
    for (k, (lo, hi)), v in zip(RANGES.items(), values):
        r[k] = lo + float(np.clip(v, 0, 1)) * (hi - lo)
    if n > 1:
        r["bore_fraction"] = min(0.25, r["bore_fraction"])
    return r


class Joint(nn.Module):
    """Geometry tokens cannot attend to language, so recovery works before any request."""

    def __init__(self, size):
        super().__init__()
        self.size = size
        d, layers = ARCHITECTURES[size]
        self.text = nn.Embedding(len(channel_edits_module.VOCAB) + 2, d, padding_idx=0)
        self.obs = nn.Linear(WIDTH, d)
        self.pos = nn.Parameter(torch.randn(1, NOBS + 2 + channel_edits_module.LENGTH, d) * 0.04)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d, 4, 2 * d, 0.05, "gelu", batch_first=True, norm_first=True
            ),
            layers,
            norm=nn.LayerNorm(d),
            enable_nested_tensor=False,
        )
        for layer in self.blocks.layers:
            for p in layer.parameters():
                if p.ndim > 1:
                    nn.init.xavier_uniform_(p)
        self.geometry = nn.Linear(d, len(STATES) + 6 + len(RANGES))
        self.action = nn.Linear(d, 5)
        mask = torch.zeros((self.pos.size(1),) * 2, dtype=torch.bool)
        mask[: NOBS + 1, NOBS + 1 :] = True
        self.register_buffer("mask", mask, persistent=False)

    def encode(self, x, t):
        obs = self.obs(x)
        blank = torch.zeros_like(obs[:, :1])
        seq = torch.cat((blank, obs, blank, self.text(t)), 1) + self.pos
        valid = torch.zeros_like(t[:, :1], dtype=torch.bool)
        pad = torch.cat((valid, x[:, :, 0] == 0, valid, t == 0), 1)
        return self.blocks(seq, mask=self.mask, src_key_padding_mask=pad)

    def forward(self, x, t):
        z = self.encode(x, t)
        state, lobes, params = self.geometry(z[:, 0]).split((len(STATES), 6, len(RANGES)), 1)
        return self.action(z[:, NOBS + 1]), state, lobes, params.sigmoid()


def distribution(logits, r, temperature):
    """Sum action probabilities when distinct actions produce the same edit."""
    n, g = r["channels"], r["through"]
    values = [
        channel_edits_module.target(a, n, g) for a in range(len(channel_edits_module.ACTIONS))
    ]
    check(
        logits.shape == (len(channel_edits_module.ACTIONS),)
        and torch.isfinite(logits).all()
        and temperature > 0,
        "invalid intent prediction",
    )
    probs = (logits.double() / temperature).softmax(-1).tolist()
    totals = np.bincount(values, weights=probs, minlength=5)
    value = int(totals.argmax())
    action = max((i for i, v in enumerate(values) if v == value), key=probs.__getitem__)
    return action, value, float(totals[value])


def decide(logits, r, temperature, threshold):
    a, v, confidence = distribution(logits, r, temperature)
    report = dict(
        action=channel_edits_module.ACTIONS[a], confidence=confidence, review_required=True
    )
    if v == channel_edits_module.ASK:
        return dict(report, status="ask", reason="specify a feasible channel change")
    if confidence < threshold:
        return dict(report, status="ask", reason="confirm which channels should be open")
    return dict(report, status="proposal", predicted_through=v)


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    check(
        obj["schema"] == SCHEMA
        and obj["vocab"] == channel_edits_module.VOCAB
        and tuple(obj["actions"]) == channel_edits_module.ACTIONS
        and obj["size"] in ARCHITECTURES,
        "incompatible checkpoint",
    )
    t, h = obj["temperature"], obj["threshold"]
    check(0.1 <= t <= 10 and 0 <= h <= 1.01, "invalid calibration")
    net = Joint(obj["size"])
    net.load_state_dict(obj["weights"])
    check(all(torch.isfinite(p).all() for p in net.parameters()), "nonfinite checkpoint")
    return net.eval(), t, h


def observe(arrays):
    # Pre-rendered cameras and points work without reference triangles.
    if "oblique_mm" in arrays:
        extra = arrays["oblique_mm"], arrays["oblique_mask"], arrays["oblique_pitch_mm"]
    else:
        extra = oblique(arrays["triangles_mm"])
    return torch.from_numpy(features(arrays, extra))[None]


@torch.inference_mode()
def predict(bundle, arrays, instruction, source):
    t = channel_edits_module.tokens(instruction)
    if 1 in t:
        return dict(status="ask", reason="unknown wording")
    net, temp, threshold = bundle
    scores = net(observe(arrays), torch.tensor([t]))
    return decide(scores[0][0], source, temp, threshold)


@torch.inference_mode()
def reconstruct(
    net,
    arrays,
    output,
    step=False,
    refine=False,
    check_channels=False,
    *,
    features_fn=None,
    origin="joint30_estimate",
):
    """Export a draft with new observations for a later, explicitly reviewed edit."""
    import tempfile

    x = (features_fn or observe)(arrays)
    _, s, lobe_scores, p = net(x, torch.zeros((1, channel_edits_module.LENGTH), dtype=torch.long))
    r = recipe(s.argmax().item(), lobe_scores.argmax().item(), p[0].numpy())
    if refine:
        from formacad.solvers.channel_refinement import refine as fit_walls

        r = fit_walls(r, arrays)
    if check_channels:
        from formacad.models.profile_encoder import channels

        check(refine, "channel checks require --refine")
        r, evidence = channels(r, arrays)
    meta, obs = fluted_module.sample(r)
    record = dict(recipe=r, mesh=meta, review_required=True, origin=origin, refined=refine)
    if check_channels:
        record["channel_evidence"] = evidence
    check(not output.exists(), "choose a fresh destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "draft"
        stage.mkdir()
        np.savez_compressed(stage / "observations.npz", **obs)
        fluted_module.export(r, stage / "part.stl")
        if step:
            from formacad.kernel.channel_step import export

            record["step"] = export(r, meta, stage / "part.step")
        (stage / "record.json").write_text(json.dumps(record, indent=2) + "\n")
        stage.rename(output)
    return record


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("edit", "reconstruct"):
        p = sub.add_parser(mode)
        for key in ("weights", "observations", "output"):
            p.add_argument("--" + key, type=Path, required=True)
        p.add_argument("--step", action="store_true")
        if mode == "reconstruct":
            p.add_argument("--refine", action="store_true")
            p.add_argument("--check-channels", action="store_true")
        if mode == "edit":
            p.add_argument("--record", type=Path, required=True)
            p.add_argument("--instruction", required=True)
    args = parser.parse_args()
    bundle = load(args.weights)
    with np.load(args.observations, allow_pickle=False) as arrays:
        if args.mode == "edit":
            result = channel_edits_module.validated_edit(
                json.loads(args.record.read_text()),
                arrays,
                args.output,
                args.step,
                lambda src, r: predict(bundle, src, args.instruction, r),
            )
        else:
            result = reconstruct(
                bundle[0], arrays, args.output, args.step, args.refine, args.check_channels
            )
    print(json.dumps(result))


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"m": "channel_edits_module", "organic28": "fluted_module"}
)
