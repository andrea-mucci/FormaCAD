"""Independently compare each numerical step against the frozen continuous draft."""

import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import time

from scipy.stats import binomtest

from formacad.eval import opening_evidence
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from formacad.solvers import local_search, opening_choice, precision, type_search
from scripts import aperture_predict as raw, aperture_study, check_readability as common
from scripts import detail_panel, specialist_panel as panel

FAMILIES = {"P2": raw.BASE, "T1": (raw.T1,)}
FIELDS = {
    "stock_yaw": ("yaw.angle",),
    "through_outline": ("through.x", "through.y", "through.diameter"),
    "through_diameter": ("through.diameter",),
    "shoulder": ("countersink.shoulder",),
}


def binding():
    modules = (opening_choice, precision, local_search, type_search, opening_evidence)
    files = [Path(m.__file__) for m in modules] + [Path(__file__)]
    return detail_panel.binding({p.name: common.digest(p) for p in files})


def changes(fields, before, after):
    result = Counter()
    for key, (target, value, *_) in before.items():
        if key[0] not in fields:
            continue
        if key not in after:
            result["unpaired"] += 1
            continue
        good = abs(target - value) <= 1
        improved = abs(target - after[key][1]) <= 1
        result.update(n=1, fixed=int(improved and not good), broke=int(good and not improved))
    return dict(result)


def paired(code, obs, truth):
    start, reason, repair = local_search.repair(code)
    if start is None:
        return dict(failure=reason, base=dict(code=None, tilt=None), steps={})
    scene = type_search.Scene(obs)
    base, details = precision.continuous(scene, start)
    old = opening_evidence._field_map(truth, base.code)
    grades = {}

    def complete(draft):
        key = repr(draft.code)
        if key not in grades:
            grades[key] = aperture_study.grade(truth, draft.code, None, False)["complete"]
        return grades[key]

    initial = complete(base)
    steps = {}
    for step, fields in FIELDS.items():
        trial, _ = opening_choice.numeric_steps(scene, base, details, (step,))
        updated = opening_evidence._field_map(truth, trial.code)
        steps[step] = dict(
            **changes(fields, old, updated),
            before=initial,
            after=complete(trial),
            changed=int(base.code != trial.code),
        )
    return dict(
        base=dict(code=base.code, tilt=base.tilt),
        trials=details["trials"],
        repair=repair,
        steps=steps,
    )


def evaluate(job):
    root, label, key, sha, study, proof = job
    path = root / "numeric" / label / (key + ".json")
    pred = root / "predictions" / label / (key + ".json")
    identity = dict(sha=sha, prediction=common.digest(pred), study=study)
    if path.exists():
        saved = common.read_unique(path)
        require(all(saved[k] == v for k, v in identity.items()), "changed numeric fit")
        return
    row = common.read_unique(pred)
    require(row["sha"] == sha and all(row[k] == v for k, v in proof.items()), "changed prediction")
    meta, obs, _ = detail_panel.read(root, key, sha)
    common.cool()
    try:
        result = deadline.bounded(180, paired, row["raw"], obs, meta["truth"])
    except (TimeoutError, RuntimeError) as exc:
        result = dict(failure=type(exc).__name__, base=dict(code=None, tilt=None), steps={})
    common.freeze(path, dict(**identity, **result))


def aggregate(rows):
    counts = {step: Counter(n=0, fixed=0, broke=0, before=0, after=0, changed=0) for step in FIELDS}
    n = failures = 0
    for row in rows:
        n += 1
        failures += int(bool(row.get("failure")))
        for step, values in row["steps"].items():
            counts[step].update(values)
    require(n > 0, "empty numeric study")
    enabled = []
    for step, count in counts.items():
        good, bad = count["fixed"], count["broke"]
        p = binomtest(good, good + bad, alternative="greater").pvalue if good + bad else 1.0
        count["p"] = float(p)
        if p <= 0.05 and good > bad:
            enabled.append(step)
    return dict(steps=counts, enabled=enabled, n=n, failures=failures)


def verified(root, label):
    folder = root / "predictions" / label
    report = common.read_unique(folder / "dev.receipt")
    inputs, proof = raw.authorize(root, "dev", label, report["device"], protocol=panel)
    version = binding()
    for key, pred in zip(inputs, raw.full_rows(folder, inputs, proof), strict=True):
        row = common.read_unique(root / "numeric" / label / (key + ".json"))
        require(
            row["sha"] == pred["sha"]
            and row["study"] == version
            and row["prediction"] == common.digest(folder / (key + ".json")),
            "stale numeric study",
        )
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=(*raw.BASE, raw.T1, "pool"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root, label = args.root, args.action
    os.umask(0o077)
    require(not (root / "selection.json").exists(), "development closed")
    if label == "pool":
        for name, labels in FAMILIES.items():
            pooled = aggregate(row for m in labels for row in verified(root, m))
            require(pooled["n"] == 1000 * len(labels), "short numeric pool")
            common.freeze(root / "numeric" / (name + ".json"), pooled)
            print(name, pooled, flush=True)
        return
    start = time.monotonic()
    folder = root / "numeric" / label
    common.folder(folder)
    pred = root / "predictions" / label
    device = common.read_unique(pred / "dev.receipt")["device"]
    inputs, proof = raw.authorize(root, "dev", label, device, protocol=panel)
    version = binding()
    with (folder / "dev.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = ((root, label, k, v, version, proof) for k, v in inputs.items())
        for _ in common.pooled(evaluate, jobs, args.workers, common.warm):
            pass
        result = aggregate(verified(root, label))
        common.freeze(folder / "dev.summary", result)
        if not (folder / "dev.time").exists():
            common.freeze(folder / "dev.time", dict(seconds=time.monotonic() - start))
        print(result)


if __name__ == "__main__":
    main()
