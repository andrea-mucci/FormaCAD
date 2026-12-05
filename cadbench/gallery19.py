"""Compile a private, offline transformer search gallery from trusted local indexes."""

import argparse
import base64
import io
import itertools
from pathlib import Path

import numpy as np
import torch

from . import gallery17, multi17, transfer18, unified19 as u
from .learn18_geometry import descriptors
from .organic16_mesh import check


def packed(vectors):
    a = vectors.cpu().numpy()
    check(np.isfinite(a).all() and np.max(np.abs(a)) <= 1.001, "invalid embedding")
    return base64.b64encode(np.rint(a.clip(-1, 1) * 32767).astype("<i2").tobytes()).decode()


def vocabulary():
    groups = [[pair[0] for pair in group] for group in u.WORDS]
    words = torch.tensor([u.tokens(" ".join(row)) for row in itertools.product(*groups)])
    return groups, words


def embed(model, stats, words, modes):
    mask = u.visibility(modes).expand(len(words), -1)
    return model(stats.expand(len(words), -1, -1), words, mask)


@torch.inference_mode()
def render(roots, weights, output):
    model = u.load(weights)
    groups, words = vocabulary()
    queries = embed(model, torch.zeros(1, 2, 52), words, ["text"])
    items = []
    for row, raw in transfer18.records(roots):
        p = row["provenance"]
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            cloud, views = multi17.features(arrays)
            pictures = gallery17.pixels(arrays)
            check(
                all(len(base64.b64decode(x)) == 4096 for x in pictures), "expected 64 pixel views"
            )
            stats = torch.tensor(
                np.stack(descriptors(cloud.numpy(), views.numpy())[:2]), dtype=torch.float32
            )[None]
        point, view = (
            embed(model, stats, words[:1], [mode])[0].tolist() for mode in ("points", "views")
        )
        items.append(
            dict(
                name=p.get("project_title") or row["asset_id"],
                id=row["asset_id"],
                credit=p["creator_credit"],
                source=p["source"],
                license=p["rights"]["license"],
                changes=p.get("changes", "See local inventory"),
                pictures=pictures,
                point=point,
                view=view,
                attributes=u.attributes(stats[0, 0].numpy()),
                fused=packed(embed(model, stats, words, ["points", "text"])),
            )
        )
    check(items, "empty gallery")
    data = dict(groups=groups, queries=queries.tolist(), items=items)
    template = (Path(__file__).resolve().parents[1] / "scripts/gallery19.html").read_text()
    with output.open("x", encoding="utf-8") as f:
        f.write(template.replace("/*DATA*/", gallery17.inline(data)))
    return len(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(render(args.dataset, args.weights, args.output))
