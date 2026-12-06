"""Matched training-set expansion for the scaled multimodal geometry transformer."""

import argparse
import json
import os
from pathlib import Path
import time

import torch

from . import joint30 as model, joint30_train as train, organic28, tools34
from .organic16_mesh import check


def fit_checkpoint(rows, calibration, path, seed, updates, device):
    start = time.monotonic()
    net = train.trainer_for(device)(rows, "scaled", seed, updates)
    seconds = time.monotonic() - start
    temperature, threshold = train.calibrate(*train.infer(net, calibration, train.CAL)[:3])
    with path.open("xb") as out:
        torch.save(
            dict(
                schema=model.SCHEMA,
                size=net.size,
                vocab=model.m.VOCAB,
                actions=model.m.ACTIONS,
                weights=net.state_dict(),
                temperature=temperature,
                threshold=threshold,
            ),
            out,
        )
    return seconds


def measure(path, rows, verified):
    net, temperature, threshold = model.load(path)
    check(net.size == "scaled", "expected scaled checkpoint")
    logits, actions, recipes, full = train.infer(net, rows, train.NOVEL)
    hidden = train.infer(net, rows, train.NOVEL, hide=True)[3]
    return dict(
        sha256=tools34.digest(path),
        parameters=sum(p.numel() for p in net.parameters()),
        full=train.geometry(rows, full),
        without_oblique=train.geometry(rows, hidden),
        calibrated=train.score(logits, actions, recipes, temperature, threshold, verified),
    )


def study(
    splits, prior, output, seeds, device, *, counts=(1024, 2048), updates=500, extended_only=False
):
    """Keep the sampler, update budget, training device, calibration and test rows fixed."""
    check(len(seeds) > 0 and len(set(seeds)) == len(seeds), "need distinct seeds")
    check(0 < counts[0] < counts[1] == len(splits["train"]), "need nested training sets")
    if extended_only:
        check(prior is None, "run the longer schedule separately from historical comparisons")
        updates *= 2
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = dict(
        device=device,
        torch=str(torch.__version__),
        hardware=(torch.cuda.get_device_name() if device == "cuda" else "cpu"),
        updates=updates,
        batch=32,
        calibration=len(splits["cal"]),
        suite="novel",
        shapes=len(splits["novel"]),
        runs=[],
    )
    verified = set()
    for seed in seeds:
        records = []
        if prior is not None:
            records.append((prior / f"scaled-{seed}.pt", "historical", counts[0], None))
        for count in counts[-1:] if extended_only else counts:
            path = output / f"scaled-{count}-{seed}.pt"
            seconds = fit_checkpoint(
                splits["train"][:count], splits["cal"], path, seed, updates, device
            )
            records.append((path, "extended" if extended_only else "matched", count, seconds))
        for path, source, count, seconds in records:
            result = dict(
                seed=seed,
                source=source,
                train=count,
                fit_seconds=seconds,
                **measure(path, splits["novel"], verified),
            )
            report["runs"].append(result)
            tools34.save(output / f"{seed}-{source}-{count}.json", result)
            print(json.dumps(result), flush=True)
    report["distinct_edit_rebuilds"] = len(verified)
    tools34.save(output / "summary.json", report)
    return report


def fresh_rows(splits, count=64):
    """New geometry in the supported 3–8 lobe range, with the same novel instructions."""
    seen = {tools34.encode(r) for rows in splits.values() for _, r in rows}
    result = []
    for index in range(3700000, 3700000 + count):
        recipe = organic28.design(index)
        key = tools34.encode(recipe)
        check(key not in seen, "repeated fresh recipe")
        seen.add(key)
        _, arrays = organic28.sample(recipe)
        result.append((model.observe(arrays)[0].numpy(), recipe))
    return result


def replay(rows, report, prior, output):
    verified = set()
    results = []
    for row in report["runs"]:
        seed, source, count = (row[k] for k in ("seed", "source", "train"))
        path = (
            prior / f"scaled-{seed}.pt"
            if source == "historical"
            else output / f"scaled-{count}-{seed}.pt"
        )
        check(tools34.digest(path) == row["sha256"], "changed checkpoint")
        results.append(dict(seed=seed, source=source, train=count, **measure(path, rows, verified)))
    result = dict(
        suite="fresh",
        start=3700000,
        shapes=len(rows),
        runs=results,
        distinct_edit_rebuilds=len(verified),
    )
    tools34.save(output / "fresh.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, required=True, help="organic28 corpus with 2048 training shapes"
    )
    p.add_argument(
        "--prior", type=Path, help="optional original Gen-30 scaled checkpoint directory"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[2901, 2902])
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--fresh", action="store_true", help="also replay on 64 new in-range designs")
    p.add_argument(
        "--extended-only",
        action="store_true",
        help="train only the larger pool for twice as many updates, matching average exposure",
    )
    args = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    train.trainer_for(args.device)
    splits = train.dataset(args.root, 2048, 64, 64)
    report = study(
        splits, args.prior, args.output, args.seeds, args.device, extended_only=args.extended_only
    )
    if args.fresh:
        replay(fresh_rows(splits), report, args.prior, args.output)


if __name__ == "__main__":
    main()
