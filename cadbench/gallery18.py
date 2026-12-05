"""Private surface explorer. Inputs must be trusted local audited dataset directories."""

import argparse
import io
from pathlib import Path
import numpy as np
import torch
from . import gallery17, transfer18, learn18, organic16 as o, revolve18


def collect(training, roots):
    model, split = transfer18.training_run(training)
    train, test = set(split["train"]), set(split["holdout"])
    items = []
    for entry, raw in transfer18.records(roots):
        p = entry["provenance"]
        key = entry["asset_id"]
        if key in train or key in test:
            o.check(
                entry["mesh"]["normalized_sha256"] == split["normalized"][key]
                and p["sha256"] == split["accepted"][key]["sha256"],
                "training identity mismatch",
            )
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            points, views = learn18.encode(model, arrays)
            pixels = gallery17.pixels(arrays)
            try:
                recipe, fit = revolve18.fit(arrays["points_mm"])
            except ValueError:
                recipe, fit = None, None
        items.append(
            dict(
                id=key,
                name=p.get("project_title") or key,
                creator=p["creator_credit"],
                url=p["source"],
                license=p["rights"]["license"],
                license_url=p["rights"].get("license_url", ""),
                changes=p.get("changes", "See source inventory"),
                units=p["unit_evidence"],
                size=entry["mesh"]["extent_mm"],
                role="Training" if key in train else "Holdout" if key in test else "Other",
                points=points.tolist(),
                views=views.tolist(),
                pixels=pixels,
                recipe=recipe,
                fit=fit,
            )
        )
    o.check(items, "empty gallery")
    return items


def render(items, output):
    page = (Path(__file__).resolve().parents[1] / "scripts/gallery18.html").read_text()
    with output.open("x", encoding="utf-8") as f:
        f.write(page.replace("/*DATA*/", gallery17.inline(items)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    render(collect(args.training, args.dataset), args.output)
