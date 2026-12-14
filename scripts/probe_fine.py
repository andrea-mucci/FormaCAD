"""Append a quarter-pitch probe to a failed native-ray development comparison."""

import argparse
import fcntl
import os
from pathlib import Path
import time

import torch

from formacad.kernel.axial_program import require
from formacad.models import opening_specialist as model
from scripts import check_readability as common, detail_panel, train_specialist

ORDER = (*model.VARIANTS, "V3")


def select(probes):
    for name in ORDER:
        if probes[name]["passed"]:
            return name

    def accuracy(name):
        bins = probes[name]["bins"]
        return tuple(bins[k]["specialist"] / max(1, bins[k]["n"]) for k in ("all/4-8", "step/4-8"))

    return max(ORDER, key=accuracy)


def extend(paired, fine):
    require(paired["V2"]["passed"] is False and "V3" not in paired, "not eligible for V3")
    for name in model.VARIANTS:
        original = paired[name]
        require(
            original["confusion"]["network"] == fine["confusion"]["network"]
            and original["bins"].keys() == fine["bins"].keys()
            and all(
                all(before.get(k, 0) == fine["bins"][key].get(k, 0) for k in ("n", "network"))
                for key, before in original["bins"].items()
            ),
            "different fitted drafts",
        )
    updated = dict(paired, V3=fine)
    updated["selected"] = select(updated)
    return updated


def probe(root):
    from scripts import fine_acquisition

    started = time.monotonic()
    require(not (root / "selection.json").exists(), "development closed")
    folder = root / "specialist"
    source = folder / "probe.json"
    paired = common.read_unique(source)
    require(paired["V2"]["passed"] is False and "V3" not in paired, "not eligible for V3")
    require(paired["attempts"] == 4000, "missing development drafts")
    require(not (root / "replay").exists(), "policy selection already started")
    for name in ORDER:
        report = common.read_unique(folder / (name + ".json"))
        require(report["weights"] == common.digest(folder / (name + ".pt")), "changed classifier")
    fine_acquisition.configure(root)
    classifier = model.load(folder / "V3.pt")
    require(classifier.variant == "V2", "expected native layers for quarter pitch")
    records = []
    attempts = 0
    for i, label, truth, obs, draft in train_specialist.development(root, "fitted"):
        scores = fine_acquisition.predict_at(
            classifier, obs, draft["code"], draft["tilt"], "dev", i
        )
        records.extend(model.probe(truth, draft["code"], scores, float(obs["pitch_mm"])))
        attempts += 1
        if attempts % 400 == 0:
            print("probed", attempts, flush=True)
    require(attempts == paired["attempts"], "short fine probe")
    fine = model.summarize(records)
    updated = extend(paired, fine)
    selected = updated["selected"]
    updated.update(
        weights=common.digest(folder / (selected + ".pt")),
        paired_probe=common.digest(source),
        fine_seconds=time.monotonic() - started,
        fine_sensor=detail_panel.binding(
            [common.digest(Path(p)) for p in (fine_acquisition.__file__, __file__)]
        ),
    )
    # Preserve the exact initial result and publish the expanded view atomically.
    archive = folder / "paired-probe.json"
    if not archive.exists():
        os.link(source, archive)
    require(common.digest(archive) == updated["paired_probe"], "paired result changed")
    output = folder / "expanded.tmp"
    common.write(output, updated)
    output.replace(source)
    print("V3", fine["bins"]["all/4-8"], fine["bins"]["step/4-8"], selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    with (args.root / "specialist/training.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        probe(args.root)
