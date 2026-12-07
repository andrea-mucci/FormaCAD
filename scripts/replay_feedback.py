"""Reproduce one historical shared-feedback stage at a time on trusted local inputs."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("data", "cache", "release", "train", "score", "compare", "verify")


MODULES = dict(
    data="formacad.data.shared_feedback_examples",
    cache="formacad.data.feedback_cache",
    real="formacad.data.real_sections",
    train="formacad.models.train_feedback",
    eval="formacad.eval.feedback_scores",
)


def require(condition):
    if not condition:
        raise ValueError("historical reproduction check failed")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(study, reports, parents):
    """Read only. Recompute the historical summary, then cross-check source means."""
    from formacad.eval import feedback_scores as scores

    paired = [read(reports / f"score{i}.json") for i in (1, 2)]
    summary = read(reports / "summary.json")
    require(summary == scores.compare(paired))
    require(summary["designs"] == 96 and summary["seeds"] == 2)
    for i, score in enumerate(paired, 1):
        require(score["ids"] == list(range(10300000, 10300096)))
        real = study / f"real{i}" / "manifest.json"
        require(len(read(real)["notices"]) == 2)
        expected = {
            "dataset": digest(study / "data/manifest.json"),
            "release": digest(real),
            "cache": digest(study / f"fast/{i}/manifest.json"),
            "parent": digest(parents / f"study{i}/metric.pt"),
        }
        require(score["hashes"] == expected and score["weights"]["parent"] == expected["parent"])
        for arm in ("feedback", "direct"):
            folder = study / f"study{i}"
            meta = read(folder / (arm + ".json"))
            require(meta["steps"] == score["steps"] == 500)
            require(meta["seed"] == score["seed"] == 4200 + i)
            require(meta["training_designs"] == 768 and meta["paired_views"] == 1536)
            require(meta["real_views"] == 996 and meta["hashes"] == expected)
            require(score["weights"][arm] == digest(folder / (arm + ".pt")))
    for condition, metrics in summary["metrics"].items():
        for key, metric in metrics.items():
            for arm, value in metric["means"].items():
                total = sum(r["scores"][condition][arm]["metrics"][key] for r in paired)
                divisor = len(paired) * (96 if key in scores.COUNTS else 1)
                require(math.isclose(total / divisor, value, abs_tol=1e-12))


def outside_checkout(path):
    require(not path.resolve().is_relative_to(ROOT))
    return path


def replay(args):
    study = args.study.resolve()
    reports = (args.reports or study).resolve()
    parents = args.parents
    stage = args.stage
    if stage != "compare" and stage != "data":
        require(parents is not None)
    if getattr(args, "deterministic", False):
        require(stage == "train")
    if stage == "verify":
        verify(study, reports, parents)
        return
    if stage == "train":
        require(args.authorize_training)
    if stage == "score" or stage == "compare":
        destination = outside_checkout(reports)
    else:
        destination = outside_checkout(study)
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)

    def call(label, module, *argv):
        # Historical commands can print sensitive input details. Confine both
        # streams to a new private log and never echo the command on failure.
        with (destination / (label + ".log")).open("xb") as log:
            subprocess.run(
                [sys.executable, "-m", MODULES[module], *map(str, argv)],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    dataset = study / "data"
    device = ["--device", args.device]
    workers = ["--workers", args.workers]
    if stage == "data":
        call("data", "data", "--output", dataset, *workers)
    elif stage == "cache":
        call(
            "cache",
            "cache",
            "--dataset",
            dataset,
            "--parents",
            *(parents / f"study{i}/metric.pt" for i in (1, 2)),
            "--output",
            study / "fast",
            "--fast",
            *workers,
            *device,
        )
    elif stage == "compare":
        call(
            "compare",
            "eval",
            "compare",
            reports / "score1.json",
            reports / "score2.json",
            "--output",
            reports / "summary.json",
        )
    else:
        for i in (1, 2):
            parent = parents / f"study{i}/metric.pt"
            release = study / f"real{i}"
            fitted = study / f"study{i}"
            common = [
                "--parent",
                parent,
                "--cache",
                study / f"fast/{i}",
                "--release",
                release,
                *device,
            ]
            if stage in ("release", "train"):
                require(args.earlier and args.prior)
                history = [
                    "--old",
                    args.earlier / f"cache{i}",
                    "--previous",
                    args.prior / f"cache{i}",
                    "--last",
                    parents / f"cache{i}",
                ]
            if stage == "release":
                require(args.source and args.joint and args.feedback and args.batch)
                call(
                    f"release{i}",
                    "real",
                    *history,
                    "--parent",
                    parent,
                    *device,
                    "--dataset",
                    dataset,
                    "--fusion",
                    args.source / "fusion",
                    "--paired",
                    args.source / "shared-data",
                    "--views",
                    args.source / "views",
                    "--joint",
                    args.joint,
                    "--earlier",
                    args.earlier / "data",
                    "--extra",
                    args.earlier / "extra",
                    "--prior",
                    args.prior / "data",
                    "--recent",
                    parents / "data",
                    "--feedback",
                    args.feedback,
                    "--batch",
                    args.batch,
                    "--external",
                    args.earlier / "external",
                    "--output",
                    release,
                )
            elif stage == "train":
                call(
                    f"train{i}",
                    "train",
                    *common,
                    *history,
                    "--output",
                    fitted,
                    "--seed",
                    4200 + i,
                    *(["--deterministic"] if getattr(args, "deterministic", False) else []),
                )
            elif stage == "score":
                call(
                    f"score{i}",
                    "eval",
                    "score",
                    *common,
                    *workers,
                    "--study",
                    fitted,
                    "--output",
                    outside_checkout(reports / f"score{i}.json"),
                )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--study", required=True, type=Path)
    for name in ("reports", "parents", "earlier", "prior", "source", "joint", "feedback", "batch"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--allow-legacy-priors", action="store_true", required=True)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Train only. Require deterministic PyTorch algorithms in fresh workers.",
    )
    parser.add_argument("--authorize-training", action="store_true")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    sys.path.insert(0, str(ROOT))
    try:
        replay(args)
    except Exception:
        raise SystemExit(
            "Historical stage failed. Check inputs and any private stage logs locally."
        ) from None
    print(
        json.dumps(dict(stage=args.stage, completed=True, legacy_priors=True, historical_only=True))
    )


if __name__ == "__main__":
    main()
