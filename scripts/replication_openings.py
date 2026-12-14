"""One independent small-opening measurement on the stored continuous fits.

Keep V3 (narrow field) and V4 (native field) separate. Neither arm changes
the primary comparison. Replay the same correction rule on a second capture
to test whether a change of classifier helps the edited CAD program.
"""

import argparse
import fcntl
import os
from pathlib import Path

import numpy as np
import torch

from formacad.eval import resolution
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from formacad.models import opening_specialist
from formacad.solvers import specialist_edits as edits, type_search
from scripts import (
    aperture_study,
    check_readability as common,
    detail_panel,
    equal_windows,
    fine_windows,
    replication_panel as panel,
    replication_study as study,
    report_aperture,
    report_replication,
)

_MODEL = None


def initialize(path, variant):
    global _MODEL
    common.warm()
    torch.set_num_threads(1)
    _MODEL = (equal_windows.load if variant == "V4" else opening_specialist.load)(path)
    # Compile the numerical loop before forking for individual native calls.
    fine_windows._warm()


def capture(variant, obs, base, posed, seed, sigma, dropout):
    """Only the simulator can see the posed object. Never use a reference cut location."""
    code, tilt = base["code"], base["tilt"]
    if variant == "V4":
        sample = equal_windows.capture(obs, code, tilt, posed, seed, sigma=sigma, dropout=dropout)
        return equal_windows.predict(_MODEL, sample)
    require(variant == "V3", "unknown sensor")
    return fine_windows.predict(
        _MODEL, obs, code, tilt, mesh=posed, seed=seed, sigma=sigma, dropout=dropout
    )


def apply(obs, base, alternatives, scores):
    scene = type_search.Scene(obs)
    draft = scene.render(**base)
    records = alternatives + edits.proposals(scene, draft, scores)
    picked = edits.choose(records, study.POLICY["edits"])
    final, _ = edits.apply(scene, draft, records, picked)
    return final.code


def unavailable(meta, pitch, reason):
    # No matched type credit on either arm of an unavailable paired probe.
    return dict(
        failure=reason,
        complete=0,
        exact=0,
        bins=equal_windows.compare(meta["truth"], None, pitch, {}, {}),
        openings=resolution.opening_scores(meta["truth"], None, None, pitch, None),
    )


def compute(variant, row, meta, obs, posed):
    base = row["base"]
    pitch = float(obs["pitch_mm"])
    if not base:
        return unavailable(meta, pitch, "no fit")
    scores = capture(
        variant,
        obs,
        base,
        posed,
        panel.seed("test", row["index"]),
        meta["noise_mm"],
        meta["dropout"],
    )
    final = apply(obs, base, row["alternatives"], scores)
    # References enter only after scoring the independent noisy crop and choosing edits.
    truth = meta["truth"]
    comparison = equal_windows.compare(truth, base["code"], pitch, row["scores"], scores)
    grade = aperture_study.grade(truth, final, None, False)
    return dict(
        bins=comparison,
        failure=grade.get("failure"),
        exact=grade["exact"],
        complete=grade["complete"],
        openings=resolution.opening_scores(
            truth, None, final if grade["executable"] else None, pitch, None
        ),
    )


def binding(root, variant):
    folder = root / "specialist"
    path = folder / (variant + ".pt")
    report = common.read_unique(path.with_suffix(".json"))
    require(
        report["weights"] == common.digest(path)
        and report["examples"] == 696957
        and report["parameters"] == 277881
        and report["updates"] == 18150,
        "changed sensor weights or training schedule",
    )
    if variant == "V4":
        require(report["source"] == common.digest(folder / "windows.json"), "changed windows")
    files = [Path(__file__), Path(equal_windows.__file__), Path(fine_windows.__file__)]
    return dict(
        cohort=common.digest(root / "selection.json"),
        sensor=variant,
        weights=report["weights"],
        source=detail_panel.binding([common.digest(p) for p in files]),
    )


def evaluate(job):
    path, identity, run, key, row, variant = job

    def one(interrupted):
        meta, obs, posed = detail_panel.read(run, key, identity["sha"])
        if interrupted:
            return unavailable(meta, float(obs["pitch_mm"]), "interrupted")
        try:
            return deadline.bounded(90, compute, variant, row, meta, obs, posed)
        except (RuntimeError, TimeoutError) as error:
            return unavailable(meta, float(obs["pitch_mm"]), type(error).__name__)

    study.attempt(path, identity, one)


def jobs(root, label, variant):
    run = study.bind(root, label)
    folder = run / variant
    files = common.read_unique(root / "test.json")
    hashes = common.read_unique(run / "fits/test.hashes")
    proof = binding(root, variant)
    for row in study.checked(run, label, "test"):
        if row["panel"] == "test":
            key = detail_panel.key("test", row["index"])
            identity = dict(**proof, sha=files[key], fit=hashes[key])
            yield folder / (key + ".json"), identity, run, key, row, variant


def run_probe(root, label, variant, workers):
    common.freeze(root / (variant + ".lock"), binding(root, variant))
    folder = study.bind(root, label) / variant
    common.folder(folder)
    path = root / "specialist" / (variant + ".pt")
    with (folder / "progress.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for _ in common.pooled(
            evaluate, jobs(root, label, variant), workers, initialize, (path, variant)
        ):
            pass
        common.freeze(
            folder / "hashes.json", {p.name: common.digest(p) for p in folder.glob("test-*.json")}
        )


def checked(root, label, variant):
    require(common.read_unique(root / (variant + ".lock")) == binding(root, variant), "arm drift")
    hashes = common.read_unique(root / "seeds" / label / variant / "hashes.json")
    require(len(hashes) == panel.SIZE["test"], "missing sensor outcomes")
    for path, identity, _, _, row, _ in jobs(root, label, variant):
        result = common.read_unique(path)
        require(
            path.with_suffix(".claim").read_text()
            == result["binding"]
            == detail_panel.binding(identity)
            and common.digest(path) == hashes[path.name],
            "changed sensor result",
        )
        yield row, result


def paired_interval(pairs, draws=5000):
    """Per-design rows contain improvement counts and all reference operations."""
    x = np.asarray(pairs, dtype=np.int64)
    require(x.ndim == 2 and x.shape[1] == 2 and len(x), "expected paired design counts")
    rng = np.random.default_rng(63)
    totals = np.array(
        [x.sum(axis=0), *(x[rng.integers(len(x), size=len(x))].sum(axis=0) for _ in range(draws))]
    )
    if not (totals[:, 1] > 0).all():
        return "—"
    change = 100 * totals[:, 0] / totals[:, 1]
    lo, hi = np.quantile(change[1:], [0.025, 0.975])
    return f"{change[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def right(openings, field):
    return sum(openings["bins"].get(size, {}).get(field, 0) for size in report_aperture.SMALL)


def render(root, variant, labels=study.LABELS):
    groups, edits_table = [], []
    ratio = report_aperture.ratio
    for family, members in report_replication.SEEDS.items():
        cohort = [s for s in labels if int(s[-4:]) in members]
        if not cohort:
            continue
        records = [pair for label in cohort for pair in checked(root, label, variant)]
        n = len(records)
        require(n == len(cohort) * panel.SIZE["test"], "missing tests")
        combined = equal_windows.combine(item["bins"] for _, item in records)
        delta = np.zeros((panel.SIZE["test"], 2), dtype=np.int64)
        total = correct = updated = 0
        for row, item in records:
            a = right(row["openings"], "final_right")
            b = right(item["openings"], "final_right")
            count = right(row["openings"], "n")
            require(
                count
                == right(item["openings"], "n")
                == item["bins"].get("all/4-8", {}).get("n", 0),
                "lost reference",
            )
            delta[row["index"]] += (b - a, count)
            total += count
            correct += a
            updated += b
        edits_table.append(
            [
                family,
                ratio(sum(r["complete"] for r, _ in records), n),
                ratio(sum(i["complete"] for _, i in records), n),
                ratio(correct, total),
                ratio(updated, total),
                paired_interval(delta),
                sum(bool(i["failure"]) for _, i in records),
            ]
        )
        for name in (
            "all/4-8",
            "all/4-6",
            "all/6-8",
            "step/4-8",
            "flat/point/4-8",
            "pocket/4-8",
            "through/4-8",
            "slot/4-8",
        ):
            c = combined[name]
            groups.append(
                [
                    family,
                    name,
                    ratio(c["found"], c["n"]),
                    c["network"],
                    c["V2"],
                    c["V4"],
                    c["V2_only"],
                    c["V4_only"],
                ]
            )
    return "\n".join(
        [
            "### Second acquisition with " + variant,
            "",
            *report_aperture.table(
                [
                    "Base",
                    "Family / px",
                    "Matched / all",
                    "Fitted right",
                    "V2 right",
                    variant + " right",
                    "V2 only",
                    variant + " only",
                ],
                groups,
            ),
            *report_aperture.table(
                [
                    "Base",
                    "V2 complete",
                    variant + " complete",
                    "V2 type 4–8",
                    variant + " type 4–8",
                    "Δ type (pp)",
                    "Unavailable or failed",
                ],
                edits_table,
            ),
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("variant", choices=("V3", "V4"))
    parser.add_argument("--seed", type=int, choices=report_replication.ALL)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    os.umask(0o077)
    if args.seed is None:
        print(render(args.root, args.variant))
    else:
        label = next(s for s in study.LABELS if int(s[-4:]) == args.seed)
        run_probe(args.root, label, args.variant, args.workers)


if __name__ == "__main__":
    main()
