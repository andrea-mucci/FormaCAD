"""Train V5 on a temporary RunPod or verify its receipts offline.

V5 uses the V4 sensor and layers. Only the loss changes. Training and
verification take the same synthetic crop descriptors as equal_windows.
"""

import argparse
import fcntl
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from formacad.data import private_io
from formacad.kernel.axial_program import require
from formacad.models import checkpoint, opening_specialist as specialist
from formacad.solvers.opening_choice import STEPS
from scripts import check_readability as common, equal_windows, fine_windows, train_specialist

STEP_IDS = tuple(specialist.CLASSES.index(kind) for kind in STEPS)
REST_IDS = tuple(i for i in range(len(specialist.CLASSES)) if i not in STEP_IDS)
SPAN_LIMIT = 10.0


class Selective(equal_windows.HalfPitch):
    """Reuse the V4 logits for a conditional step objective with no extra parameters."""

    objective = dict(name="small-step-log-score-v1", span_lt_px=SPAN_LIMIT, steps=list(STEPS))

    def __init__(self, variant="V5"):
        require(variant == "V5", "expected V5")
        super().__init__()
        self.variant = variant

    @staticmethod
    def loss(logits, labels, meta):
        """Add a three-way log score for counterbore, countersink and everything else.

        This equals the binary step-vs-rest loss plus the conditional sibling
        loss on true steps. Non-steps penalize *both* false step predictions,
        so the optimum does not deliberately inflate step probabilities.
        The input span is jittered, in native pixels, and uses the major
        dimension of a pocket or slot. It differs from the grading bin.
        """
        full = F.cross_entropy(logits, labels, reduction="none")
        step = torch.logsumexp(logits[:, STEP_IDS], dim=1)
        rest = torch.logsumexp(logits[:, REST_IDS], dim=1)
        is_step = (labels == STEP_IDS[0]) | (labels == STEP_IDS[1])
        extra = torch.where(is_step, full, F.softplus(step - rest))
        return (full + torch.where(meta[:, 2] < SPAN_LIMIT, extra, 0.0)).mean()


def load(path, device="cpu"):
    model, _ = checkpoint.restore(
        path,
        Selective,
        schema=specialist.SCHEMA,
        variant="V5",
        classes=specialist.CLASSES,
        objective=Selective.objective,
    )
    return model.to(device)


V5 = equal_windows.V4._replace(name="V5", variant="V5", load=load)


def compare(current, previous):
    """Require the same cases and annotations. Count geometry and sensor replay matches."""
    require(
        previous["protocol"] == "V4"
        and current["protocol"] == "V5"
        and all(current[k] == previous[k] for k in ("crops", "counts", "zoom", "side")),
        "different V4/V5 training release",
    )
    matched = dict(lineage=0, settings=0)
    for left, right in zip(current["proofs"], previous["proofs"], strict=True):
        require(
            all(left[k] == right[k] for k in ("indices", "annotations")),
            "different V4/V5 training annotations",
        )
        for field in matched:
            matched[field] += int(left[field] == right[field])
    return matched


def verify(root, path, *, paired=None):
    """Check all copied receipts. A paired V4 release stays on the local machine."""
    fine_windows.verify(root, path, protocol=V5)
    folder = root / "specialist"
    report = private_io.read_unique(folder / "V5.json")
    require(
        report["objective"] == Selective.objective
        and report["digest_variant"] == "V4"
        and len(bytes.fromhex(report["examples_sha256"])) == 32
        and [row["epoch"] for row in report["epochs"]]
        == list(range(1, train_specialist.EPOCHS + 1)),
        "wrong V5 objective, ordered array digest or schedule",
    )
    if paired is not None:
        current = private_io.read_unique(folder / "windows.json")
        matched = compare(current, private_io.read_unique(paired))
        original = private_io.read_unique(paired.with_name("V4.json"))
        require(original["source"] == common.digest(paired), "changed V4 training release")
        print(
            "verified matched V4/V5 annotations",
            len(current["proofs"]),
            matched,
            "identical ordered arrays",
            report["examples_sha256"] == original["examples_sha256"],
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path, help="synthetic crops.npz from window_examples.export")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--temporary", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--paired", type=Path, help="local V4 windows.json alongside V4.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    if args.verify:
        require(not args.train, "offline verification only")
        verify(args.root, args.path, paired=args.paired)
        return
    require(
        args.paired is None and bool(os.environ.get("RUNPOD_POD_ID")) and args.workers > 0,
        "requires a temporary Pod with synthetic crops only",
    )
    folder = args.root / "specialist"
    common.folder(folder)
    with (folder / "training.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(
            not (args.root / "selection.json").exists()
            and not any(folder.glob("*.pt"))
            and not (folder / "V5.json").exists(),
            "need an independent V5 worker",
        )
        if not (folder / "windows.json").exists():
            fine_windows.prepare(args.root, args.path, args.workers, protocol=V5)
        fine_windows.verify(args.root, args.path, protocol=V5, trained=False)
        if args.train:
            torch.cuda.set_per_process_memory_fraction(
                min(0.7, 5_800_000_000 / torch.cuda.get_device_properties(0).total_memory)
            )
            train_specialist.train(
                args.root,
                V5.variant,
                shape=(V5.channels, V5.side, V5.side),
                factory=Selective,
                restore=load,
            )
            verify(args.root, args.path)


if __name__ == "__main__":
    main()
