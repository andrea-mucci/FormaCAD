"""Optional Gen-17 retrieval checkpoint trained on the 24 proper cube rotations."""

import argparse
import hashlib
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .multi17 import DEFAULT, Encoder, features, load
from .multi17_shapes import CLASSES, caption, mesh, unseen
from .multi17_train import SEED, evaluate, loss, sideways
from .organic16_mesh import targets

# Each output axis reads one signed source axis. Exclude reflections to preserve handedness.
ROTATIONS = tuple(
    (order, signs)
    for order in permutations(range(3))
    for signs in product((1, -1), repeat=3)
    if np.linalg.det(np.eye(3)[list(order)] * np.asarray(signs)[:, None]) > 0
)
BACK = ((1, 0, 2), (-1, -1, -1))
STEPS = 600


def turn(x, rotation):
    order, signs = rotation
    return np.ascontiguousarray(x[..., list(order)] * np.array(signs))


def views_for(front, back, rotation):
    """Select actual opposite-side renders when the camera direction reverses."""
    order, signs = rotation
    result = torch.empty_like(front)
    for axis, original in enumerate(order):
        if signs[axis] == 1:
            source, axes, direction = front, (0, 1, 2), 1
        else:
            source, axes, direction = back, BACK[0], -1
        camera = axes.index(original)
        tile = source[[camera, camera + 3]]
        col, row = (axis + 1) % 3, (axis + 2) % 3
        if axes[(camera + 1) % 3] != order[col]:
            tile = tile.transpose(-1, -2)
        if signs[col] != direction:
            tile = tile.flip(-1)
        if signs[row] != direction:
            tile = tile.flip(-2)
        result[[axis, axis + 3]] = tile
    return result


def render(tri):
    return features(targets(tri, n=512)[1])


def augment(tri):
    cloud, front = render(tri)
    _, back = render(turn(tri, BACK))
    clouds = torch.stack(
        [
            torch.from_numpy(turn(cloud.numpy().reshape(-1, 3), r)).float().reshape_as(cloud)
            for r in ROTATIONS
        ]
    )
    views = torch.stack([views_for(front, back, r) for r in ROTATIONS])
    return clouds, views


def training_data(train):
    n = 3 * len(train)
    clouds = torch.empty((n, 24, 512, 6))
    views = torch.empty((n, 24, 6, 64, 64))
    for i in range(n):
        clouds[i], views[i] = augment(mesh(*train[i % len(train)], i // len(train)))
    return clouds, views


def fit(train, clouds, views, *, rotate):
    torch.manual_seed(SEED)
    model = Encoder()
    captions = torch.stack([model.tokens([caption(k, v) for k in train]) for v in range(3)])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    n = len(train)
    index = torch.arange(n)
    for _ in range(STEPS):
        ids = index + n * torch.randint(3, (n,))
        text = F.normalize(model.text(captions[torch.randint(3, (n,)), index]))
        pose = torch.randint(len(ROTATIONS), (n,))
        if not rotate:
            pose.zero_()
        geometry = model.geometry(clouds[ids, pose], views[ids, pose])
        objective = sum(loss(text, value) for value in geometry.values()) / len(geometry)
        opt.zero_grad()
        objective.backward()
        opt.step()
    return model.eval()


def gallery(angle):
    # A fixed unseen orientation about X, rendered again from the actual triangles.
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    matrix = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    rows = [render(mesh(*key, 3) @ matrix.T) for key in CLASSES]
    return tuple(torch.stack(group) for group in zip(*rows))


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = [key for key in CLASSES if not unseen(key)]
    clouds, views = training_data(train)
    augmented = fit(train, clouds, views, rotate=True)
    path = output / "pose17.pt"
    torch.save(
        dict(
            schema="formacad.multi17.v1",
            vocab=augmented.vocab,
            model=augmented.state_dict(),
            synthetic_only=True,
            cube_rotations=24,
        ),
        path,
    )
    control = fit(train, clouds, views, rotate=False)
    del clouds, views
    galleries = {"upright": gallery(0), "sideways": sideways(), "oblique_x_35": gallery(35)}
    models = {"default": load(), "matched_upright": control, "augmented": augmented}
    scores = {
        label: {pose: evaluate(model, *inputs) for pose, inputs in galleries.items()}
        for label, model in models.items()
    }
    report = dict(
        seed=SEED,
        training_meshes=3 * len(train),
        training_rotations=len(ROTATIONS),
        matched_steps=STEPS,
        default_steps=225,
        scope="Same 54 procedural test meshes and captions in three separately ranked galleries. The 35-degree rotation is absent from training.",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        default_sha256=hashlib.sha256(DEFAULT.read_bytes()).hexdigest(),
        scores=scores,
    )
    (output / "pose.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    for label, result in scores.items():
        print(
            label,
            {
                pose: [row["all"]["top1"] for row in modes["fused"].values()]
                for pose, modes in result.items()
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
