"""Train licence-separated, scale-free occupancy probes on replayed private releases."""

import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from formacad.data import (
    fusion_examples,
    fusion_intake,
    observations,
    private_io,
    reviewed_shapes,
    sources,
)
from formacad.eval import real, section_balance, section_extension
from formacad.inspect.training_pool import require


def panels(index_list, training, standing, cache, extension, extra):
    snapshot, panel, grids = section_extension.checked_panel(
        index_list, training, standing, extension
    )
    evidence = private_io.read_unique(extra / "evidence.json")
    require(evidence["panel"] == real.file_hash(snapshot))
    cases = dict(standing=list(real.inputs(standing, cache)), extra=[])
    for i, (row, sha) in enumerate(zip(panel, evidence["captures"], strict=True)):
        path = extra / f"{i}.npz"
        require(sha and real.file_hash(path) == sha)
        with np.load(path, allow_pickle=False) as arrays:
            cases["extra"].append((row, dict(arrays)))
    for records in cases.values():
        for row, arrays in records:
            require(
                row["source"]["rights"].get("local_evaluation") == "allow" and arrays is not None
            )
            grids.add(reviewed_shapes.grid_hash(arrays["truth"]))
    return cases, grids


def run(index_list, training, standing, cache, extension, extra, bindings, output):
    private_io.private_output(output)
    cases, grids = panels(index_list, training, standing, cache, extension, extra)
    report = reviewed_shapes.build(index_list, training, standing, bindings, grids, output)
    real.write(output / "pool.json", report)
    return study(output, cases, report, historical(index_list, training, standing))


def features(arrays):
    """Signed depth slack in voxel units, sorted for axis invariance. No truth input."""
    cameras = observations.frame(arrays)[2]
    bins = np.floor((np.arange(32) + 0.5) * 62 / 32).astype(int)
    axes = []
    for axis, image in enumerate(cameras):
        depth = image[np.ix_(bins, bins)]
        slack = np.expand_dims(32 * depth, axis) - (np.arange(32) + 0.5).reshape(
            tuple(32 if i == axis else 1 for i in range(3))
        )
        # Floor preserves the sign for the zero-threshold depth-carving control.
        axes.append(np.floor(slack).clip(-32, 31).transpose(2, 0, 1))
    return np.sort(np.stack(axes, -1), axis=-1).astype(np.int8)


def fit(rows, seed):
    """Exact voxel-weighted BCE compressed to sufficient positive and total counts."""
    x = np.concatenate([features(row).reshape(-1, 3) for row in rows])
    y = np.concatenate([row["truth"].ravel() for row in rows])
    bins, inverse, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    positives = np.bincount(inverse, weights=y)
    inputs = torch.tensor(bins, dtype=torch.float32) / 32
    labels = torch.tensor(positives / counts, dtype=torch.float32)
    weights = torch.tensor(counts / len(y), dtype=torch.float32)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(3, 12), torch.nn.SiLU(), torch.nn.Linear(12, 1))
    optimizer = torch.optim.Adam(net.parameters(), lr=0.035)
    for _ in range(200):
        optimizer.zero_grad()
        logits = net(inputs).flatten()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels, weight=weights, reduction="sum"
        )
        require(torch.isfinite(loss).item())
        loss.backward()
        optimizer.step()
    return net.eval()


def measure(truth, mask):
    a, b = [x & ~ndimage.binary_erosion(x) for x in (truth, mask)]
    return [
        2 * float((a & b).sum()) / (a.sum() + b.sum()),
        float(fusion_intake.betti(truth) == fusion_intake.betti(mask)),
    ]


@torch.no_grad()
def compare(cases, nets):
    values = []
    groups = []
    for row, arrays in cases:
        groups.append(row["group"])
        x = features(arrays)
        inputs = torch.tensor(x, dtype=torch.float32) / 32
        masks = [x[..., 0] >= 0, *[(net(inputs)[..., 0] >= 0).numpy() for net in nets]]
        scores = np.array([measure(arrays["truth"], mask) for mask in masks])
        values.append(np.concatenate([scores.ravel(), scores[1:].mean(0) - scores[0]]))
    columns = [
        arm + "_" + metric
        for arm in ("carve", "seed_5101", "seed_5102", "mean_gain")
        for metric in ("boundary_f1", "exact_betti")
    ]
    return dict(groups=groups, values=np.asarray(values).tolist()), dict(
        attempts=len(cases),
        creators=len(set(groups)),
        **dict(zip(columns, real.bootstrap(groups, values), strict=True)),
    )


def historical(index_list, training, standing):
    found, _ = section_balance.release(index_list, training, standing)
    inventory = {real.key(row): row for row in real.inventory(index_list)[0]}
    result = []
    for _, directory, record in found:
        row = inventory[record["key"]]
        require(row["provenance"]["rights"]["license"] == "CC BY-SA 4.0")
        raw = sources.blob(Path(row["root"]) / "bounded", row["file"], sources.LIMIT)
        require(real.digest(raw) == row["sha256"])
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            arrays = dict(data)
        data = fusion_examples.read(directory, record)
        center, span = observations.frame(arrays)[3:]
        require(np.allclose(center, data["center"]) and np.allclose(span, data["span"]))
        require(reviewed_shapes.grid_hash(data["truth"]) == record["grid"])
        result.append(dict(**arrays, truth=data["truth"]))
    return result


def contrast(first, second):
    require(first["groups"] == second["groups"])

    def mean(records):
        values = np.asarray(records["values"])
        return (values[:, 2:4] + values[:, 4:6]) / 2

    scores = real.bootstrap(first["groups"], mean(second) - mean(first))
    return dict(boundary_f1=scores[0], exact_betti=scores[1])


def study(output, cases, report, historical_rows):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    summaries = {}
    screen = private_io.read_unique(output / "screen.json")
    for licence in report["separate"]:
        folder = output / licence.replace(" ", "_")
        manifest = folder / "manifest.json"
        require(real.file_hash(manifest) == screen["releases"][licence])
        release = private_io.read_unique(manifest)
        require(
            release["private"] is release["local_training_only"] is True
            and release["redistribution"] == release["weight_release"] == "deny"
        )
        rows = []
        for key, record in release["rows"].items():
            require(
                record["license"] == licence and len(key) == 64 and bytes.fromhex(key).hex() == key
            )
            path = folder / (key + ".npz")
            require(real.file_hash(path) == record["sha256"])
            with np.load(path, allow_pickle=False) as data:
                require(reviewed_shapes.grid_hash(data["truth"]) == record["grid"])
                rows.append(dict(data))
        arms = {licence: rows}
        if licence == "CC BY-SA 4.0":
            arms.update(historical=historical_rows, expanded=historical_rows + rows)
        paired = {}
        for arm, inputs in arms.items():
            folder = output / arm.replace(" ", "_")
            folder.mkdir(mode=0o700, exist_ok=True)
            nets = []
            weights = []
            for seed in (5101, 5102):
                net = fit(inputs, seed)
                nets.append(net)
                path = folder / f"{seed}.npz"
                with path.open("xb") as stream:
                    np.savez(stream, **{k: v.detach().numpy() for k, v in net.state_dict().items()})
                weights.append(real.file_hash(path))
            evidence = {}
            summaries[arm] = {}
            for panel, records in cases.items():
                evidence[panel], summaries[arm][panel] = compare(records, nets)
            real.write(
                folder / "evidence.json",
                dict(
                    private=True,
                    redistribution="deny",
                    weight_release="deny",
                    training_meshes=len(inputs),
                    weights=weights,
                    panels=evidence,
                ),
            )
            paired[arm] = evidence
        if "expanded" in paired:
            summaries["expanded_minus_historical"] = {
                name: contrast(paired["historical"][name], paired["expanded"][name])
                for name in cases
            }
    real.write(output / "summary.json", summaries)
    return dict(pool=report, study=summaries)


def main(argv=None):
    parser = real.Parser(description=__doc__)
    for name in ("index-list", "standing", "cache", "extension", "extra", "bindings", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--training", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        print(json.dumps(run(**vars(args)), allow_nan=False, sort_keys=True, indent=2))
    except Exception:
        parser.exit(1, "Private shape replay refused. Check local inputs and permissions.\n")


if __name__ == "__main__":
    main()
