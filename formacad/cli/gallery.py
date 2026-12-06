"""Build a self-contained private viewer from a trusted, locally audited catalog."""

import argparse
import base64
import io
import json
from pathlib import Path
import numpy as np
import torch

import formacad.models.primitives as primitives_module
import formacad.data.primitive_shapes as primitive_shapes_module
import formacad.data.sources as sources_module


def pixels(arrays):
    result = []
    for depth, mask in zip(arrays["depth_mm"], arrays["mask"], strict=True):
        values = depth[mask]
        plane = np.zeros(depth.shape, dtype=np.uint8)
        plane[mask] = 1 + np.rint(
            254 * (values - values.min()) / max(float(np.ptp(values)), 1e-9)
        ).astype(np.uint8)
        result.append(base64.b64encode(plane[::-1].tobytes()).decode())
    return result


def inline(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=True).replace("<", r"\u003c")


@torch.inference_mode()
def render(folder, output, weights=primitives_module.DEFAULT):
    info = json.loads((folder / "summary.json").read_text())
    sources_module.check(
        sources_module.digest(Path(weights).read_bytes()) == info["weights_sha256"],
        "use the audited checkpoint",
    )
    inputs = json.loads((folder / "inputs.json").read_text())
    model = primitives_module.load(weights)
    items = []
    for line in (folder / "catalog.jsonl").read_text().splitlines():
        row = json.loads(line)["representative"]
        entry = row["entry"]
        p = entry["provenance"]
        root = folder / inputs[row["dataset"]]["directory"]
        raw = sources_module.blob(root, entry["file"], sources_module.LIMIT)
        sources_module.check(sources_module.digest(raw) == entry["sha256"], "changed arrays")
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            cloud, views = primitives_module.features(arrays)
            vector = model.geometry(cloud[None], views[None])["fused"][0]
            items.append(
                dict(
                    name=p.get("project_title") or entry["asset_id"],
                    id=entry["asset_id"],
                    author=p["creator_credit"],
                    source=p["source"],
                    license=p["rights"]["license"],
                    license_url=p["rights"].get("license_url", ""),
                    caption=entry.get("caption"),
                    origin=(p.get("caption") or {}).get("origin", "unlabelled"),
                    changes=p.get("changes", "See inventory for processing details."),
                    units=p["unit_evidence"],
                    size=entry["mesh"]["extent_mm"],
                    faces=entry["mesh"]["faces"],
                    views=pixels(arrays),
                    vector=vector.tolist(),
                )
            )
    sources_module.check(len(items) == info["gallery"] and items, "gallery count mismatch")
    labels = [" ".join(key) for key in primitive_shapes_module.CLASSES]
    queries = dict(zip(labels, model.encode_text(labels).tolist(), strict=True))
    page = (Path(__file__).resolve().parents[2] / "scripts/gallery17.html").read_text()
    with output.open("x", encoding="utf-8") as f:
        f.write(page.replace("/*DATA*/", inline(dict(items=items, queries=queries))))
    return len(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--weights", type=Path, default=primitives_module.DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(render(args.catalog, args.output, args.weights))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "multi17": "primitives_module",
        "multi17_shapes": "primitive_shapes_module",
        "o": "sources_module",
    },
)
