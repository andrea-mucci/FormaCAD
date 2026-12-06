"""Joint audit and point/view instance retrieval on reviewed local Gen-16 galleries."""

import argparse
from collections import Counter
import json
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import formacad.models.primitives as primitives_module
import formacad.data.sources as sources_module

MAX_ROWS = 2048


def read(root, name):
    return json.loads(
        sources_module.blob(root, name, sources_module.LIMIT),
        object_pairs_hook=sources_module.unique,
    )


def verified(root, manifest, scratch):
    """Regenerate before inference. Never deserialize arrays supplied by a gallery."""
    summary = read(root, "summary.json")
    rows = sources_module.inventory(manifest)
    sources_module.check(
        summary["inventory_sha256"] == sources_module.digest_lines(rows),
        "inventory digest mismatch",
    )
    actual = sources_module.build(
        manifest,
        scratch,
        samples=summary["points"],
        creator_holdout=summary["creator_holdout"],
        binary_limit=summary["binary_stl_limit"],
    )
    sources_module.check(actual == summary, "rebuild summary mismatch")
    for name in ("index.jsonl", "quarantine.json"):
        if name == "index.jsonl" and not actual["accepted"]:
            info = (root / name).lstat()
            sources_module.check(
                stat.S_ISREG(info.st_mode) and info.st_size == 0, "expected empty index"
            )
            continue
        sources_module.check(
            sources_module.blob(root, name, sources_module.LIMIT)
            == sources_module.blob(scratch, name, sources_module.LIMIT),
            "rebuild mismatch in " + name,
        )
    accepted = []
    for line in (scratch / "index.jsonl").read_text().splitlines():
        entry = json.loads(line)
        data = sources_module.blob(root, entry["file"], sources_module.LIMIT)
        sources_module.check(
            sources_module.digest(data) == entry["sha256"], "array digest mismatch"
        )
        accepted.append(entry)
    return rows, accepted


def audit(datasets, scratch):
    records = {}
    gallery = {}
    denied = set()
    for i, (root, manifest) in enumerate(datasets):
        dest = scratch / str(i)
        rows, accepted = verified(root, manifest, dest)
        sources_module.check(
            not records.keys() & rows.keys(), "asset IDs must be unique across inventories"
        )
        records.update(rows)
        for row in rows.values():
            for source in (row, row.get("caption")):
                if isinstance(source, dict):
                    try:
                        sources_module.authorize(source)
                    except ValueError:
                        if isinstance(source.get("sha256"), str):
                            denied.add(source["sha256"])
        for entry in accepted:
            gallery[entry["asset_id"]] = dict(dataset=i, entry=entry)
    sources_module.check(gallery, "empty gallery")
    errors = {}
    # Include rejected manifest records as bridges for project, family, caption and creator checks.
    sources_module.isolate(
        records, {k: v["entry"]["mesh"] for k, v in gallery.items()}, errors, True
    )
    sources_module.check(not errors.keys() & gallery.keys(), "connected assets cross splits")
    distinct = {}
    for key, row in sorted(gallery.items()):
        r = records[key]
        for source in (r, r.get("caption")):
            if source:
                sources_module.check(
                    source["sha256"] not in denied, "conflicting permissions across inventories"
                )
        fp = row["entry"]["mesh"]["normalized_sha256"]
        distinct.setdefault(fp, []).append(row)
    return list(distinct.values()), len(records)


def recall(scores):
    """Worst rank within ties, so file order cannot inflate exact-match retrieval."""
    sources_module.check(
        scores.ndim == 2 and scores.shape[0] == scores.shape[1] > 0 and np.isfinite(scores).all(),
        "invalid similarity matrix",
    )
    ranks = (scores >= np.diag(scores)[:, None]).sum(1)
    return dict(
        top1=int((ranks == 1).sum()),
        top5=int((ranks <= 5).sum()),
        recall_at_1=float((ranks == 1).mean()),
        recall_at_5=float((ranks <= 5).mean()),
    )


@torch.inference_mode()
def evaluate(model, groups, scratch):
    points = []
    views = []
    for group in groups:
        first = group[0]
        path = scratch / str(first["dataset"]) / first["entry"]["file"]
        with np.load(path, allow_pickle=False) as data:
            cloud, images = primitives_module.features(data)
        vectors = model.geometry(cloud[None], images[None])
        points.append(vectors["points"])
        views.append(vectors["views"])
    scores = (torch.cat(points) @ torch.cat(views).T).cpu().numpy()
    n = len(groups)
    return dict(
        gallery=n,
        uniform_random=dict(recall_at_1=1 / n, recall_at_5=min(5, n) / n),
        points_to_views=recall(scores),
        views_to_points=recall(scores.T),
    )


def build(datasets, output, weights=primitives_module.DEFAULT):
    datasets = [(Path(d), Path(m)) for d, m in datasets]
    output = Path(output)
    sources_module.check(not output.exists(), "use a fresh private output directory")
    sources_module.check(
        datasets and sum(len(sources_module.inventory(m)) for _, m in datasets) <= MAX_ROWS,
        "supply 1 to 2048 total inventory rows",
    )
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        groups, total = audit(datasets, scratch)
        checkpoint = sources_module.digest(Path(weights).read_bytes())
        result = evaluate(primitives_module.load(weights), groups, scratch)
        sources_module.check(
            checkpoint == sources_module.digest(Path(weights).read_bytes()),
            "weights changed during evaluation",
        )
        accepted = sum(map(len, groups))
        result.update(
            schema="formacad.catalog.v1",
            inventory_rows=total,
            accepted_before_dedup=accepted,
            quarantined=total - accepted,
            aliases=accepted - len(groups),
            representatives_by_dataset=dict(Counter(str(g[0]["dataset"]) for g in groups)),
            weights_sha256=checkpoint,
            scope="Development gallery. Match two representations derived from the same mesh, without fitting. No semantic, generation or independent test claim.",
        )
        output.mkdir(mode=0o700, parents=True)
        sources_module.write(
            output / "inputs.json",
            [dict(directory=str(d.resolve()), manifest=str(m.resolve())) for d, m in datasets],
        )
        with (output / "catalog.jsonl").open("x") as f:
            for group in groups:
                f.write(
                    json.dumps(dict(representative=group[0], aliases=group[1:]), sort_keys=True)
                    + "\n"
                )
        sources_module.write(output / "summary.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        nargs=2,
        metavar=("DIRECTORY", "INVENTORY"),
        action="append",
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=primitives_module.DEFAULT)
    a = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(build(a.dataset, a.output, a.weights), indent=2))


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"multi17": "primitives_module", "o": "sources_module"})
