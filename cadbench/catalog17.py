"""Joint audit and point/view instance retrieval on reviewed local Gen-16 galleries."""

import argparse
from collections import Counter
import json
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import multi17, organic16 as o

MAX_ROWS = 2048


def read(root, name):
    return json.loads(o.blob(root, name, o.LIMIT), object_pairs_hook=o.unique)


def verified(root, manifest, scratch):
    """Regenerate before inference. Never deserialize arrays supplied by a gallery."""
    summary = read(root, "summary.json")
    rows = o.inventory(manifest)
    o.check(summary["inventory_sha256"] == o.digest_lines(rows), "inventory digest mismatch")
    actual = o.build(
        manifest,
        scratch,
        samples=summary["points"],
        creator_holdout=summary["creator_holdout"],
        binary_limit=summary["binary_stl_limit"],
    )
    o.check(actual == summary, "rebuild summary mismatch")
    for name in ("index.jsonl", "quarantine.json"):
        if name == "index.jsonl" and not actual["accepted"]:
            info = (root / name).lstat()
            o.check(stat.S_ISREG(info.st_mode) and info.st_size == 0, "expected empty index")
            continue
        o.check(
            o.blob(root, name, o.LIMIT) == o.blob(scratch, name, o.LIMIT),
            "rebuild mismatch in " + name,
        )
    accepted = []
    for line in (scratch / "index.jsonl").read_text().splitlines():
        entry = json.loads(line)
        data = o.blob(root, entry["file"], o.LIMIT)
        o.check(o.digest(data) == entry["sha256"], "array digest mismatch")
        accepted.append(entry)
    return rows, accepted


def audit(datasets, scratch):
    records = {}
    gallery = {}
    denied = set()
    for i, (root, manifest) in enumerate(datasets):
        dest = scratch / str(i)
        rows, accepted = verified(root, manifest, dest)
        o.check(not records.keys() & rows.keys(), "asset IDs must be unique across inventories")
        records.update(rows)
        for row in rows.values():
            for source in (row, row.get("caption")):
                if isinstance(source, dict):
                    try:
                        o.authorize(source)
                    except ValueError:
                        if isinstance(source.get("sha256"), str):
                            denied.add(source["sha256"])
        for entry in accepted:
            gallery[entry["asset_id"]] = dict(dataset=i, entry=entry)
    o.check(gallery, "empty gallery")
    errors = {}
    # Include rejected manifest records as bridges for project, family, caption and creator checks.
    o.isolate(records, {k: v["entry"]["mesh"] for k, v in gallery.items()}, errors, True)
    o.check(not errors.keys() & gallery.keys(), "connected assets cross splits")
    distinct = {}
    for key, row in sorted(gallery.items()):
        r = records[key]
        for source in (r, r.get("caption")):
            if source:
                o.check(
                    source["sha256"] not in denied, "conflicting permissions across inventories"
                )
        fp = row["entry"]["mesh"]["normalized_sha256"]
        distinct.setdefault(fp, []).append(row)
    return list(distinct.values()), len(records)


def recall(scores):
    """Worst rank within ties, so file order cannot inflate exact-match retrieval."""
    o.check(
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
            cloud, images = multi17.features(data)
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


def build(datasets, output, weights=multi17.DEFAULT):
    datasets = [(Path(d), Path(m)) for d, m in datasets]
    output = Path(output)
    o.check(not output.exists(), "use a fresh private output directory")
    o.check(
        datasets and sum(len(o.inventory(m)) for _, m in datasets) <= MAX_ROWS,
        "supply 1 to 2048 total inventory rows",
    )
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        groups, total = audit(datasets, scratch)
        checkpoint = o.digest(Path(weights).read_bytes())
        result = evaluate(multi17.load(weights), groups, scratch)
        o.check(
            checkpoint == o.digest(Path(weights).read_bytes()), "weights changed during evaluation"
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
        o.write(
            output / "inputs.json",
            [dict(directory=str(d.resolve()), manifest=str(m.resolve())) for d, m in datasets],
        )
        with (output / "catalog.jsonl").open("x") as f:
            for group in groups:
                f.write(
                    json.dumps(dict(representative=group[0], aliases=group[1:]), sort_keys=True)
                    + "\n"
                )
        o.write(output / "summary.json", result)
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
    parser.add_argument("--weights", type=Path, default=multi17.DEFAULT)
    a = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(build(a.dataset, a.output, a.weights), indent=2))


if __name__ == "__main__":
    main()
