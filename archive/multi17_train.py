"""Reproduce the synthetic multimodal retrieval experiment on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .multi17 import Encoder, features
from .multi17_shapes import CLASSES, caption, mesh, unseen
from .organic16_mesh import targets

SEED = 1701
EPOCHS = 75


def dataset():
    train = [key for key in CLASSES if not unseen(key)]
    pairs = [(key, i) for i in range(3) for key in train] + [(key, 3) for key in CLASSES]
    clouds, views = [], []
    fingerprints = set()
    for key, variant in pairs:
        meta, arrays = targets(mesh(*key, variant), n=512)
        fingerprints.add(meta["normalized_sha256"])
        cloud, view = features(arrays)
        clouds.append(cloud)
        views.append(view)
    if len(fingerprints) != len(pairs):
        raise ValueError("Equivalent geometry across examples")
    return train, torch.stack(clouds), torch.stack(views)


def sideways():
    """Rotate the entire gallery +90 degrees about X before sampling and rendering."""
    rows = []
    for key in CLASSES:
        tri = mesh(*key, 3)
        turned = tri[..., [0, 2, 1]].copy()
        turned[..., 1] *= -1
        _, arrays = targets(turned, n=512)
        rows.append(features(arrays))
    return tuple(torch.stack(group) for group in zip(*rows))


def loss(text, geometry):
    logits = text @ geometry.T / 0.075
    labels = torch.arange(len(text))
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def fit(model, train, clouds, views):
    # Each batch contains exactly one shape and description per training class.
    captions = torch.stack([model.tokens([caption(k, v) for k in train]) for v in range(3)])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    index = torch.arange(len(train))
    for _ in range(EPOCHS):
        for _ in range(3):
            ids = index + len(train) * torch.randint(3, (len(train),))
            text = F.normalize(model.text(captions[torch.randint(3, (len(train),)), index]))
            geometry = model.geometry(clouds[ids], views[ids])
            objective = sum(loss(text, value) for value in geometry.values()) / len(geometry)
            opt.zero_grad()
            objective.backward()
            opt.step()


def scores(similarity):
    # Rank ties pessimistically. Every query has a single matching item.
    ranks = (similarity >= similarity.diag()[:, None]).sum(1)
    mask = torch.tensor([unseen(key) for key in CLASSES])
    return {
        label: dict(
            queries=len(r),
            top1=int((r == 1).sum()),
            top5=int((r <= 5).sum()),
            mrr=round(r.float().reciprocal().mean().item(), 6),
        )
        for label, r in (
            ("all", ranks),
            ("seen_combinations", ranks[~mask]),
            ("unseen_combinations", ranks[mask]),
        )
    }


@torch.inference_mode()
def evaluate(model, clouds, views):
    n = len(CLASSES)
    text = model.encode_text([caption(k, 3) for k in CLASSES])
    vectors = model.geometry(clouds[-n:], views[-n:])
    return {
        name: dict(text_to_shape=scores(text @ value.T), shape_to_text=scores(value @ text.T))
        for name, value in vectors.items()
    }


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    train, clouds, views = dataset()
    model = Encoder()
    baseline = evaluate(model, clouds, views)
    fit(model, train, clouds[: -len(CLASSES)], views[: -len(CLASSES)])
    path = output / "multi17.pt"
    torch.save(
        dict(
            schema="formacad.multi17.v1",
            vocab=model.vocab,
            model=model.state_dict(),
            synthetic_only=True,
        ),
        path,
    )
    report = dict(
        seed=SEED,
        epochs=EPOCHS,
        training_meshes=3 * len(train),
        training_combinations=len(train),
        gallery_meshes=len(CLASSES),
        gallery_unseen_combinations=sum(map(unseen, CLASSES)),
        scope="Procedural radial families. Held-out dimensions and wording use familiar attributes. No human or external meshes.",
        parameters=sum(p.numel() for p in model.parameters()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        random_top1=1 / len(CLASSES),
        random_top5=5 / len(CLASSES),
        untrained=baseline,
        trained=evaluate(model.eval(), clouds, views),
        rotated_x_90=evaluate(model, *sideways()),
    )
    (output / "multi.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["trained"]["fused"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
