"""Compare frozen models on identical geometry and controlled description retrieval."""

import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from . import learn18, organic16 as o, unified19 as u
from .unified19_data import arrays, read
from .unified19_train import verify


def hits(scores, positive):
    """Rank the best compatible item, placing tied negatives before that item."""
    o.check(
        scores.shape == positive.shape and positive.any(1).all() and torch.isfinite(scores).all(),
        "invalid scores",
    )
    best = scores.masked_fill(~positive, -torch.inf).amax(1, keepdim=True)
    ranks = 1 + ((scores >= best) & ~positive).sum(1)
    n = len(ranks)
    a, b = int((ranks == 1).sum()), int((ranks <= 5).sum())
    return dict(queries=n, top1=a, top5=b, recall_at_1=a / n, recall_at_5=b / n)


def aggregate(trials):
    out = {}
    for key in trials[0]:
        counts = {name: sum(t[key][name] for t in trials) for name in ("queries", "top1", "top5")}
        out[key] = dict(
            **counts,
            recall_at_1=counts["top1"] / counts["queries"],
            recall_at_5=counts["top5"] / counts["queries"],
        )
    return out


def classes(labels):
    return torch.tensor([u.attributes(s) for s in labels])


@torch.inference_mode()
def trial(model, previous, stats, labels):
    x = torch.as_tensor(stats, dtype=torch.float32)
    p, v = x.unbind(1)
    words = torch.tensor([u.tokens(u.caption(s, 2)) for s in labels])
    actual = classes(labels)
    unique, inverse = torch.unique(actual, dim=0, return_inverse=True)
    reps = torch.tensor([int(torch.where(inverse == i)[0][0]) for i in range(len(unique))])
    positive = (unique[:, None] == actual[None]).all(-1)
    exact = torch.eye(len(x), dtype=torch.bool)

    def embed(modes, t=words):
        return model(x, t, u.visibility(modes).expand(len(x), -1))

    point = embed(["points"])
    view = embed(["views"])
    both = embed(["points", "views"])
    text = embed(["text"])
    # Shift the class, not the row, so repeated phrases do not accidentally match.
    wrong = words[reps[(inverse + 1) % len(unique)]]
    previous_scores = -torch.linalg.vector_norm(previous(p, 0)[:, None] - previous(v, 1), dim=2)
    raw = -torch.linalg.vector_norm(p[:, None] - v, dim=2)
    out = {}
    for name, matrix in (("gen18", previous_scores), ("raw", raw), ("gen19", point @ view.T)):
        out[name + "_points_to_views"] = hits(matrix, exact)
        out[name + "_views_to_points"] = hits(matrix.T, exact)
    for source, target, vector, gallery in (
        ("points", "views", point, view),
        ("views", "points", view, point),
    ):
        suffix = "_" + source + "_to_" + target
        out["joint_text" + suffix] = hits(embed([source, "text"]) @ gallery.T, exact)
        out["wrong_text" + suffix] = hits(embed([source, "text"], wrong) @ gallery.T, exact)
        out["mean_text" + suffix] = hits(F.normalize(vector + text) @ gallery.T, exact)
    for name, geometry in (("points", point), ("views", view), ("both", both)):
        matrix = text[reps] @ geometry.T
        out["text_to_" + name] = hits(matrix, positive)
        out[name + "_to_text"] = hits(matrix.T, positive.T)
    # A strong non-neural reference knows the synthetic vocabulary and thresholds.
    for name, data in (("points", p), ("views", v)):
        rule = -(unique[:, None] - classes(data.numpy())[None]).abs().sum(-1).float()
        out["rule_text_to_" + name] = hits(rule, positive)
        out["rule_" + name + "_to_text"] = hits(rule.T, positive.T)
    return out


def evaluate(model, previous, stats, labels):
    reports = [trial(model, previous, x, labels) for x in stats.transpose(1, 0, 2, 3)]
    return dict(
        gallery=len(labels),
        unique_descriptions=len(torch.unique(classes(labels), dim=0)),
        aligned=reports[0],
        rotated=aggregate(reports[1:]),
        per_rotation=reports[1:],
    )


def frozen(directory, previous):
    training = read(directory / "training.json")
    path = directory / "model.pt"
    o.check(o.digest(path.read_bytes()) == training["weights_sha256"], "changed unified model")
    baseline = read(previous / "summary.json")
    o.check(
        training["split_sha256"] == baseline["split_sha256"]
        and o.digest((previous / "model.pt").read_bytes()) == baseline["weights_sha256"],
        "changed comparator",
    )
    return u.load(path), learn18.load(previous / "model.pt"), training, baseline


def run(cache, directory):
    manifest, ledger = verify(cache)
    model, previous, training, baseline = frozen(directory, Path(manifest["previous"]))
    o.check(
        training["training_sha256"] == manifest["digests"]["train"],
        "different training observations",
    )
    stats, labels = arrays(cache, "holdout")
    o.check(len(stats) == len(labels) == len(ledger["holdout"]), "holdout count mismatch")
    result = evaluate(model, previous, stats, labels)
    for now, then in zip(
        [result["aligned"], *result["per_rotation"]],
        [baseline["aligned"], *baseline["per_rotation"]],
        strict=True,
    ):
        for direction in ("points_to_views", "views_to_points"):
            for k in ("top1", "top5"):
                o.check(
                    now["gen18_" + direction][k] == then["learned"][direction][k],
                    "Gen-18 replay mismatch",
                )
    _, train_labels = arrays(cache, "train")
    result.update(
        training=training,
        gen18_replay_verified=True,
        seen_description_classes=len(
            set(map(u.attributes, labels)) & set(map(u.attributes, train_labels))
        ),
        scope="Reused development gallery. Descriptions are generated from independent surface samples of the same objects. Each unique description can match multiple objects. Rotations repeat the same gallery.",
    )
    o.write(directory / "summary.json", result)
    print(json.dumps(result["aligned"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    run(args.cache, args.model)
