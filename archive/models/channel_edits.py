"""Joint instruction and surface attention for editable fluted channel designs."""

import argparse
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn

import formacad.data.fluted as fluted_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.channel_editor29.v1"
SIZES = {"compact": (32, 2), "large": (96, 4)}
ACTIONS = ("open_all", "close_all", "open_next", "close_last", "ask")
ASK = 4
TRAIN = (
    (
        "open all channels",
        "make every well go through",
        "drill all the way through every bore",
        "remove every floor",
    ),
    (
        "close all channels",
        "make every channel blind",
        "seal all the bottom openings",
        "add a floor to every bore",
    ),
    (
        "open one more channel",
        "make the next well go through",
        "drill through one more bore",
        "remove the next floor",
    ),
    (
        "close one through channel",
        "make the last through channel blind",
        "seal the last bottom opening",
        "add a floor to the last passage",
    ),
    ("change the channels", "adjust a bore", "alter the openings", "edit the part"),
)
SHIFT = (
    "open every bore all the way through",
    "close every bottom opening",
    "open the next blind bore",
    "close the last passage",
    "adjust the part",
)


def words(s):
    return re.findall("[a-z]+|[0-9]+|[^a-z0-9.,!?\\s]", s.lower())


VOCAB = {
    w: i + 2 for i, w in enumerate(sorted({w for group in TRAIN for s in group for w in words(s)}))
}
LENGTH = 12


def tokens(s):
    w = words(s)
    check(0 < len(w) <= LENGTH, "expected a short channel edit")
    return [VOCAB.get(t, 1) for t in w] + [0] * (LENGTH - len(w))


def regions(mask):
    # Enclosed regions in the top plane include both blind wells and passages.
    exterior = np.pad(mask, 1)
    labels, n = ndi.label(~exterior, np.ones((3, 3)))
    return [labels[1:-1, 1:-1] == i for i in range(1, n + 1) if i != labels[0, 0]]


def features(arrays):
    """Two observation tokens plus up to three mouth tokens. No recipe fields."""
    pts, normals = [np.asarray(arrays[k], float) for k in ("points_mm", "normals")]
    mask = np.asarray(arrays["mask"], bool)
    depth = np.asarray(arrays["depth_mm"], float)
    check(
        pts.shape == normals.shape
        and pts.ndim == 2
        and pts.shape[1] == 3
        and len(pts) > 0
        and mask.shape == depth.shape == (3, 64, 64)
        and mask[2].any()
        and all(np.isfinite(x).all() for x in (pts, normals, depth)),
        "invalid observations",
    )
    z = pts[:, 2]
    h = float(np.ptp(z))
    check(h > 0, "flat samples")
    levels = (z - z.min()) / h
    floors = levels[(normals[:, 2] > 0.99999) & (levels > 0.02) & (levels < 0.95)]
    out = np.zeros((5, 8), np.float32)
    out[0] = [
        1,
        min(1, len(floors) / 40),
        float(np.median(floors)) if len(floors) else 0,
        *np.histogram(levels, bins=5, range=(0, 1))[0] / len(z),
    ]
    valid = mask[2]
    top = depth[2][valid].max()
    drop = (top - depth[2]) / h
    mouths = sorted(regions(valid & (drop < 1e-4)), key=lambda x: -x.sum())[:3]
    visible = len(regions(valid))
    out[1] = [
        1,
        len(mouths) / 3,
        min(3, visible) / 3,
        *mask.mean(axis=(1, 2)),
        valid.mean(),
        np.mean(valid & (drop > 0.5)),
    ]
    for row, area in zip(out[2:], mouths):
        d = drop[area & valid]
        # A flat interior patch often marks the floor of a blind channel.
        inner = d[(d > 0.55) & (d < 0.96)]
        plateau = np.unique(np.round(inner, 5), return_counts=True)[1].max(initial=0)
        row[:] = [
            1,
            area.mean() * 10,
            (~valid[area]).mean(),
            d.max(initial=0),
            d.mean() if d.size else 0,
            plateau / area.sum(),
            min(plateau, 4) / 4,
            inner.size / area.sum(),
        ]
    return out


def target(action, n, g):
    """Canonical channel ordering makes incremental edits reversible."""
    check(0 <= g <= n <= 3 and n > 0 and 0 <= action <= ASK, "invalid program")
    value = (n, 0, g + 1, g - 1, ASK)[action]
    return value if 0 <= value <= n and value != g else ASK


class Editor(nn.Module):
    def __init__(self, size):
        super().__init__()
        d, layers = SIZES[size]
        self.size = size
        self.text = nn.Embedding(len(VOCAB) + 2, d, padding_idx=0)
        self.obs = nn.Linear(8, d)
        self.position = nn.Parameter(torch.randn(1, 6 + LENGTH, d) * 0.04)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d, 4, dim_feedforward=2 * d, dropout=0.05, batch_first=True, activation="gelu"
            ),
            layers,
            enable_nested_tensor=False,
        )
        # Distinct initial weights across blocks.
        for layer in self.blocks.layers:
            for p in layer.parameters():
                if p.ndim > 1:
                    nn.init.xavier_uniform_(p)
        self.head = nn.Linear(d, 18)

    def forward(self, x, t):
        y = torch.cat((self.obs(x), self.text(t)), dim=1)
        y = torch.cat((torch.zeros_like(y[:, :1]), y), dim=1) + self.position
        pad = torch.cat(
            (torch.zeros_like(t[:, :1], dtype=torch.bool), x[:, :, 0] == 0, t == 0), dim=1
        )
        return self.head(self.blocks(y, src_key_padding_mask=pad)[:, 0]).split((5, 5, 4, 4), dim=-1)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(
        state["schema"] == SCHEMA
        and state["vocab"] == VOCAB
        and tuple(state["actions"]) == ACTIONS,
        "incompatible checkpoint",
    )
    model = Editor(state["size"])
    model.load_state_dict(state["weights"])
    return model.eval()


def decision(pred, recipe):
    action, value, n, g = map(int, pred)
    reason = None
    if (n, g) != (recipe["channels"], recipe["through"]):
        reason = "observations disagree with the source channel counts"
    elif value == ASK or action == ASK:
        reason = "specify a feasible change to the through channels"
    elif target(action, n, g) != value:
        reason = "operation and predicted through count disagree"
    return dict(
        action=ACTIONS[action],
        predicted_through=value if value != ASK else None,
        observed_channels=n,
        observed_through=g,
        reason=reason,
        status="ask" if reason else "proposal",
    )


@torch.inference_mode()
def predict(model, arrays, instruction, recipe):
    t = tokens(instruction)
    if 1 in t:
        return dict(status="ask", reason="unknown wording")
    scores = model(torch.from_numpy(features(arrays))[None], torch.tensor([t]))
    return decision([a.argmax(-1).item() for a in scores], recipe)


def edit(model, record, arrays, instruction, output, step=False):
    return validated_edit(
        record, arrays, output, step, lambda source, r: predict(model, source, instruction, r)
    )


def validated_edit(record, arrays, output, step, propose):
    """Check observations, then hand the regenerated source to an editor."""
    recipe = record["recipe"]
    meta, source = fluted_module.sample(recipe)
    check(meta["normalized_sha256"] == record["mesh"]["normalized_sha256"], "stale source recipe")
    for key in ("points_mm", "normals", "depth_mm", "mask"):
        check(
            np.array_equal(arrays[key], source[key]), "observations do not match the source recipe"
        )
    report = propose(source, recipe)
    check(not output.exists(), "choose a fresh destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "edit"
        stage.mkdir()
        if report["status"] == "proposal":
            revised = dict(recipe, through=report["predicted_through"])
            meta, obs = fluted_module.sample(revised)
            (stage / "record.json").write_text(
                json.dumps(dict(recipe=revised, mesh=meta), indent=2) + "\n"
            )
            np.savez_compressed(stage / "observations.npz", **obs)
            fluted_module.export(revised, stage / "part.stl")
            if step:
                from formacad.kernel.channel_step import export

                report["step"] = export(revised, meta, stage / "part.step")
        (stage / "decision.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    return report


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("edit")
    for arg in ("weights", "record", "observations", "output"):
        e.add_argument("--" + arg, type=Path, required=True)
    e.add_argument("--instruction", required=True)
    e.add_argument("--step", action="store_true")
    b = sub.add_parser("benchmark")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--train", type=int, default=1024)
    b.add_argument("--test", type=int, default=64)
    b.add_argument("--updates", type=int, default=500)
    b.add_argument("--seeds", type=int, nargs="+", default=[2901, 2902])
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.mode == "edit":
        with np.load(args.observations, allow_pickle=False) as a:
            print(
                json.dumps(
                    edit(
                        load(args.weights),
                        json.loads(args.record.read_text()),
                        a,
                        args.instruction,
                        args.output,
                        args.step,
                    )
                )
            )
    else:
        from formacad.models.train_channel_edits import benchmark

        benchmark(args)


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"organic28": "fluted_module"})
