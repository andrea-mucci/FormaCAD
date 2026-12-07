"""Paired creator weighting trial. Only aggregate diagnostics leave local storage."""

from collections import Counter
from pathlib import Path
import json
import os

import numpy as np
import torch

from formacad.data import fusion_examples, private_io
from formacad.eval import real
from formacad.eval.real import require
from formacad.inspect import training_pool
from formacad.models import late_fusion, metric_encoder, section_residual

ARMS = ("raw", "threshold", "uniform", "balanced")
METRICS = ("section_iou", "exact_sections")
SEEDS = (4801, 4802)


def split(groups):
    ordered = sorted(set(groups), key=lambda g: real.digest(("balance-v1:" + g).encode()))
    held = set(ordered[::5])
    require(len(held) >= 2 and len(ordered) - len(held) >= 2)
    return [group in held for group in groups]


def release(index_list, training, standing):
    training_pool.run(index_list, training, standing)
    rows, _ = real.inventory(index_list)
    owners = real.creator_groups(rows)
    inventory = {real.key(row): row for row in rows}
    found = []
    for path in training:
        data = real.read(path)
        require(
            data["private"] is True and data["redistribution"] == data["weight_release"] == "deny"
        )
        if "groups" in data:
            records = data["groups"]["train"]
            directory = path.parent / "cache"
        else:
            records = data["releases"]["training"]["rows"] if "releases" in data else data["rows"]
            directory = path.parent
        for record in records:
            row = inventory[record["key"]]
            require(
                training_pool.screened(row)
                and row["provenance"]["rights"]["license"] == "CC BY-SA 4.0"
            )
            require(
                len(record["key"]) == 64 and bytes.fromhex(record["key"]).hex() == record["key"]
            )
            found.append((owners[real.creator_keys(row)[0]], directory, record))
    for field in ("key", "grid"):
        require(len({r[field] for _, _, r in found}) == len(found))
    held = split([g for g, _, _ in found])
    sides = [set(), set()]
    for flag, (_, _, record) in zip(held, found, strict=True):
        sides[flag].update(real.identity(inventory[record["key"]]))
    require(sides[0].isdisjoint(sides[1]))
    return found, held


def released_case(directory, record):
    data = fusion_examples.read(directory, record)
    truth = data["truth"]
    require(truth.dtype == bool and truth.shape == (32,) * 3 and truth.any())
    require(real.digest(np.packbits(truth).tobytes()) == record["grid"])
    return np.stack(
        [fusion_examples.view(data, mode) for mode in fusion_examples.CONDITIONS]
    ), real.ends(truth)


@torch.no_grad()
def encode(fields, case, device):
    features, truth = case
    views = torch.from_numpy(features).to(device)
    require(len(views) == 6)
    planes = torch.stack([late_fusion.evidence(field(views).sigmoid()) for field in fields])
    require(torch.isfinite(planes).all().item())
    return planes, truth


def train(cases, groups, output):
    models = []
    for index, seed in enumerate(SEEDS):
        planes = torch.cat([case[index] for case, _ in cases])
        targets = (
            torch.from_numpy(np.stack([y for _, y in cases]))
            .to(planes.device)
            .float()
            .repeat_interleave(6, dim=0)
        )
        cutoffs = [0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.65, 0.3, 0.7]

        def score(cut):
            mask = planes[:, :2] >= cut
            truth = targets.bool()
            return ((mask & truth).sum((-2, -1)) / (mask | truth).sum((-2, -1))).mean().item()

        heads = {"threshold": max(cutoffs, key=score)}
        for arm in ("uniform", "balanced"):
            net = section_residual.fit(
                planes, targets, np.repeat(groups, 6), seed, arm == "balanced"
            )
            heads[arm] = net
            torch.save(
                dict(
                    private=True,
                    redistribution="deny",
                    weight_release="deny",
                    seed=seed,
                    arm=arm,
                    weights=net.state_dict(),
                ),
                output / f"{seed}-{arm}.pt",
            )
        models.append(heads)
    return models


@torch.no_grad()
def measure(models, case):
    if case is None:
        return None
    features, truth = case
    result = []
    for heads, planes in zip(models, features, strict=True):
        masks = {"raw": planes[:, :2] >= 0.5, "threshold": planes[:, :2] >= heads["threshold"]}
        for arm in ("uniform", "balanced"):
            logits = heads[arm](planes)
            require(torch.isfinite(logits).all().item())
            masks[arm] = logits >= 0
        result.append(
            [
                [
                    [scores[metric] for metric in METRICS]
                    for scores in map(
                        lambda mask: real.measure(mask, truth), masks[arm].cpu().numpy()
                    )
                ]
                for arm in ARMS
            ]
        )
    return result


def summary(groups, records):
    require(len(groups) == len(records))
    shape = (2, len(ARMS), 6, len(METRICS))
    values = np.stack([np.zeros(shape) if row is None else row for row in records])
    require(values.shape == (len(groups), *shape) and np.all((values >= 0) & (values <= 1)))
    report = dict(attempts=len(groups), creators=len(set(groups)), missing=records.count(None))
    for index, metric in enumerate(METRICS):
        means = values[..., index].mean(axis=3)
        pairs = [(i, 0) for i in range(1, 4)] + [(2, 1), (3, 1), (3, 2)]
        names = [*ARMS, *[ARMS[i] + "_minus_" + ARMS[j] for i, j in pairs]]

        def stats(matrix):
            joined = np.column_stack([matrix, *[matrix[:, i] - matrix[:, j] for i, j in pairs]])
            return dict(zip(names, map(real.interval, real.bootstrap(groups, joined)), strict=True))

        report[metric] = dict(
            paired=stats(means.mean(1)), lineages=[stats(m) for m in means.transpose(1, 0, 2)]
        )
    return report


def compare_raw(previous, standing_scores):
    require(previous["groups"] == [group for group, _ in standing_scores])
    for old, (_, new) in zip(previous["records"], standing_scores, strict=True):
        require((old is None) == (new is None))
        if new is not None:
            expected = [
                [[view[key] for key in METRICS] for view in lineage] for lineage in old["raw"]
            ]
            require(expected == [lineage[0] for lineage in new])


def run(index_list, training, standing, cache, parents, reference, output, device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    private_io.private_output(output)
    found, held = release(index_list, training, standing)
    hashes = list(map(real.file_hash, parents))
    require(len(hashes) == len(set(hashes)) == 2)
    previous = real.read(reference / "evidence.json")
    require(
        previous["private"] is True and previous["panel"] == real.file_hash(standing / "panel.json")
    )
    require(previous["models"][:2] == hashes)
    fields = [
        metric_encoder.load(path).field.to(device).eval().requires_grad_(False) for path in parents
    ]
    groups = [g for (g, _, _), flag in zip(found, held, strict=True) if not flag]
    cases = [
        encode(fields, released_case(directory, row), device)
        for (_, directory, row), flag in zip(found, held, strict=True)
        if not flag
    ]
    models = train(cases, groups, output)
    evidence = dict(
        private=True,
        redistribution="deny",
        weight_release="deny",
        parents=hashes,
        reference=real.file_hash(reference / "evidence.json"),
        panel=real.file_hash(standing / "panel.json"),
        cache=real.file_hash(cache / "manifest.json"),
        training=list(map(real.file_hash, training)),
        fit_groups=groups,
        weights=[
            real.file_hash(output / f"{seed}-{arm}.pt")
            for seed in SEEDS
            for arm in ("uniform", "balanced")
        ],
    )
    report = dict(
        fit=training_pool.concentration(list(Counter(groups).values())),
        parameters=sum(p.numel() for p in models[0]["uniform"].parameters()),
        thresholds=[heads["threshold"] for heads in models],
    )
    validation = [
        (g, measure(models, encode(fields, released_case(directory, row), device)))
        for (g, directory, row), flag in zip(found, held, strict=True)
        if flag
    ]
    standing_scores = []
    grids = {row["grid"] for _, _, row in found}
    for row, arrays in real.inputs(standing, cache):
        case = None
        if arrays is not None:
            require(real.digest(np.packbits(arrays["truth"]).tobytes()) not in grids)
            case = encode(fields, real.features((row, arrays)), device)
        standing_scores.append((row["group"], measure(models, case)))
    compare_raw(previous, standing_scores)
    for name, items in (("validation", validation), ("standing", standing_scores)):
        labels, records = map(list, zip(*items, strict=True))
        evidence[name] = dict(groups=labels, records=records)
        report[name] = summary(labels, records)
    real.write(output / "evidence.json", evidence)
    real.write(output / "summary.json", report)
    return report


def main(argv=None):
    parser = real.Parser(description=__doc__)
    for arg in ("index-list", "standing", "cache", "reference", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--training", nargs="+", type=Path, required=True)
    parser.add_argument("--parents", nargs=2, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        with real.quiet():
            result = run(**vars(args))
        print(json.dumps(result, allow_nan=False))
    except Exception:
        parser.exit(1, "Section trial refused. Check private frozen inputs and device locally.\n")


if __name__ == "__main__":
    main()
