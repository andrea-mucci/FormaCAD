"""Replay existing Git permissions and split guards for private, scale-free shape labels."""

from collections import Counter
import io
from pathlib import Path

import numpy as np

from formacad.data import (
    aperture_intake,
    channel_intake,
    hull_intake,
    mesh_io,
    observations,
    private_io,
    source_intake,
    sources,
)
from formacad.eval import real
from formacad.inspect import training_pool
from formacad.inspect.training_pool import require
from formacad.solvers import transfer


def reviewed(row, policy):
    """Replay pinned provenance on the actual bytes before label generation."""
    info = row["provenance"]
    require(training_pool.screened(row) and info["scale_verified"] is False)
    root = Path(row["root"])
    key = sources.ident(info["asset_id"])
    raw = sources.asset(root, info, sources.LIMIT)
    review = sources.blob(root, f"reviews/{key}.json", 65536)
    licence = sources.blob(root, f"reviews/{key}.license", 65536)
    require(hull_intake.metadata(review, raw, licence, "training", policy=policy) == info)
    require(
        hull_intake.credits([info]) in sources.blob(root, "CREDITS.txt", sources.LIMIT).decode()
    )
    tri = mesh_io.read_mesh(raw, ".stl")
    meta, arrays = mesh_io.targets(tri)
    require(meta == row["mesh"])
    return tri, arrays


def groups_with_aliases(tags):
    """Merge recorded aliases transitively, including links through unselected records."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for key, items in tags.items():
        for tag in items:
            if tag[0] in ("creator", "credit"):
                require(bool(tag[1]))
                a, b = sorted((find(("mesh", key)), find(tag)))
                parent[b] = a
    return {key: find(("mesh", key))[1] for key in tags}


def guards(index_list):
    tags, signatures = {}, {}
    for row, raw in transfer.records([Path(s) for s in index_list.read_text().splitlines()]):
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            key = real.key(row)
            tags[key], signatures[key] = channel_intake.signature(
                row["provenance"], row["mesh"], arrays
            )
    return tags, signatures


def excluded(rows, selected, tags, signatures):
    owners = groups_with_aliases(tags)
    protected = {
        real.key(row) for row in rows if row["provenance"].get("intended_use") != "training"
    }
    blocked = set().union(*(tags[key] for key in protected))
    held = {owners[key] for key in protected}
    keys = list(signatures)
    matrix = np.asarray(list(signatures.values()))
    reasons = {}
    for key in selected:
        if owners[key] in held or tags[key] & blocked:
            reasons[key] = "protected"
        else:
            hits = source_intake.near_mask(signatures[key], matrix)
            hits[keys.index(key)] = False
            if hits.any():
                reasons[key] = "similar_surface"
    return owners, reasons


def grid_hash(mask):
    require(mask.dtype == bool and mask.shape == (32,) * 3 and mask.any())
    return real.digest(np.packbits(mask).tobytes())


def build(index_list, training, standing, bindings, forbidden_grids, output):
    report = training_pool.run(index_list, training, standing)
    rows, sources_hashes = real.inventory(index_list)
    old = real.training_keys(training)
    candidates = {
        real.key(r): r for r in rows if training_pool.screened(r) and real.key(r) not in old
    }
    policies = {}
    for binding in private_io.read_unique(bindings):
        root = binding["root"]
        require(root not in policies and any(r["root"] == root for r in candidates.values()))
        hull_intake.audit(Path(root) / "reviews", Path(binding["evidence"]))
        policies[root] = private_io.read_unique(Path(binding["policy"]))
    tags, signatures = guards(index_list)
    require(set(tags) == set(map(real.key, rows)))
    owners, reasons = excluded(rows, candidates, tags, signatures)
    protected = [real.key(r) for r in rows if r["provenance"].get("intended_use") != "training"]
    held = {owners[k] for k in protected}
    blocked = set().union(*(tags[k] for k in protected))
    require(all(owners[k] not in held and tags[k].isdisjoint(blocked) for k in old))
    seen = set(forbidden_grids)
    admitted = {}
    for key, row in sorted(candidates.items()):
        if row["root"] not in policies:
            reasons[key] = "no_git_binding"
        if key in reasons:
            continue
        tri, arrays = reviewed(row, policies[row["root"]])
        try:
            center, span = observations.frame(arrays)[3:]
            truth = aperture_intake.raster(tri, center, span, 32)
        except ValueError:
            reasons[key] = "raster_failed"
            continue
        if not truth.any():
            reasons[key] = "empty_grid"
            continue
        grid = grid_hash(truth)
        if grid in seen:
            reasons[key] = "duplicate_grid"
            continue
        seen.add(grid)
        label = row["provenance"]["rights"]["license"]
        folder = output / label.replace(" ", "_")
        folder.mkdir(mode=0o700, exist_ok=True)
        path = folder / (key + ".npz")
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays, truth=truth)
        admitted[key] = dict(
            license=label,
            grid=grid,
            sha256=real.file_hash(path),
            creator=owners[key],
            provenance=row["provenance"],
        )
    require(
        admitted
        and set(admitted).isdisjoint(reasons)
        and set(admitted) | set(reasons) == set(candidates)
    )

    def diversity(keys):
        counts = Counter(owners[key] for key in keys)
        return dict(
            **training_pool.concentration(list(counts.values())),
            largest_share=max(counts.values()) / len(keys),
        )

    licences = sorted({r["license"] for r in admitted.values()})
    separate = {}
    for label in licences:
        records = {k: r for k, r in admitted.items() if r["license"] == label}
        folder = output / label.replace(" ", "_")
        real.write(
            folder / "manifest.json",
            dict(
                private=True,
                local_training_only=True,
                redistribution="deny",
                weight_release="deny",
                scale_verified=False,
                rows=records,
            ),
        )
        (folder / "CREDITS.txt").write_text(
            hull_intake.credits([r["provenance"] for r in records.values()])
        )
        separate[label] = diversity(records)
    real.write(
        output / "screen.json",
        dict(
            private=True,
            sources=sources_hashes,
            bindings=real.file_hash(bindings),
            standing=real.file_hash(standing / "panel.json"),
            rejected=reasons,
            releases={
                s: real.file_hash(output / s.replace(" ", "_") / "manifest.json") for s in licences
            },
        ),
    )
    return dict(
        inventory=report["inventory"]["meshes"],
        candidates=len(candidates),
        rejected=dict(Counter(reasons.values())),
        before=diversity(old),
        added=diversity(admitted),
        expanded_by_sa=diversity(
            old | {k for k, r in admitted.items() if r["license"] == "CC BY-SA 4.0"}
        ),
        combined_inventory=diversity(old | set(admitted)),
        separate=separate,
        added_scale_verified=0,
    )
