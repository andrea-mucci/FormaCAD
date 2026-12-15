"""Local T1 confirmation with a single-window budget and paired return rules.

Lock the decision code, panels, three T1 checkpoints, V2, V4 and V5 training
recipe before inference. Bind the new V5 weights separately before the first
second exposure. Keep all receipts, observations and proposals private.
"""

import argparse
import fcntl
import os
from pathlib import Path
import time

import torch

from formacad.eval import resolution, return_policy
from formacad.inspect import mouth_guard, rescan, scan_reliability, scan_screen
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from formacad.models import opening_specialist as specialist
from formacad.solvers import opening_choice, specialist_edits as edits, surface_fit, type_search
from scripts import (
    aperture_predict as raw,
    check_detail,
    check_readability as common,
    detail_panel,
    equal_windows,
    fine_windows,
    replication_study as prior,
    select_aperture,
    selective_capture,
    selective_panel as panel,
    selective_train,
    specialist_study,
)

LABELS = prior.LABELS[-3:]
POLICY = prior.POLICY
_MODELS = {}


def source():
    root = Path(__file__).resolve().parents[1]
    paths = list((root / "formacad").rglob("*.py"))
    paths.extend(p for p in (root / "scripts").glob("*.py") if not p.name.startswith("report_"))
    return detail_panel.binding({str(p.relative_to(root)): common.digest(p) for p in paths})


def protocol(root):
    checks = common.read_unique(root / "checks/splits.json")
    require(
        checks["captures"] == sum(panel.SIZE.values())
        and checks["designs"] == 192000 + panel.SIZE["test"] + panel.SIZE["ordinary"]
        and checks["scope_shapes"] == sum(panel.SIZE[s] for s in panel.SCOPE)
        and common.read_unique(root / "generator.json")
        == dict(source=common.digest(Path(panel.__file__)), size=panel.SIZE),
        "wrong capture panel",
    )
    for split in panel.GROUPS:
        files = common.read_unique(root / (split + ".json"))
        require(
            set(files) == {detail_panel.key(p, i) for p, i in panel.plan(split)}
            and detail_panel.binding(files) == checks["panels"][split],
            "changed capture release",
        )
    previous = root / "previous"
    training = check_detail.train_digest(root, 192000)
    parent = common.read_unique(previous / "selection.json")
    require(parent["training"] == training and parent["policy"] == POLICY, "changed policy")
    models = {}
    for label in LABELS:
        locked = common.read_unique(previous / "seeds" / label / "selection.json")
        models[label] = common.digest(root / "models" / (label + ".pt"))
        require(
            locked["models"] == {label: models[label]}
            and all(locked[k] == v for k, v in parent.items()),
            "changed Gen-63 T1",
        )
    native = common.digest(root / "specialist/V2.pt")
    old = common.digest(root / "specialist/V4.pt")
    require(
        native == parent["specialist"]
        and old == common.read_unique(previous / "V4.lock")["weights"]
        and common.read_unique(previous / "specialist/windows.json")["crops"]
        == common.digest(root / "cloud/crops.npz"),
        "changed prior specialist or synthetic inputs",
    )
    return dict(
        training=training,
        panels=checks["panels"],
        checks=common.digest(root / "checks/splits.json"),
        V2=native,
        V4=old,
        V5=selective_train.Selective.objective,
        predictor=detail_panel.binding(
            dict(raw=raw.source(), panels=common.digest(Path(panel.__file__)))
        ),
        models=models,
        policies={label: POLICY for label in LABELS},
        allowed={label: list(panel.GROUPS) for label in LABELS},
        ordinary_only=[],
        max_windows=1,
        study=source(),
    )


def sensor(root):
    folder = root / "specialist"
    report = common.read_unique(folder / "V5.json")
    require(
        report["source"] == common.digest(folder / "windows.json")
        and report["weights"] == common.digest(folder / "V5.pt")
        and report["examples"] == 696957
        and report["parameters"] == 277881
        and report["updates"] == 18150
        and report["objective"] == selective_train.Selective.objective,
        "changed V5",
    )
    return dict(
        study=common.digest(root / "selection.json"),
        report=common.digest(folder / "V5.json"),
        weights=report["weights"],
    )


def initialize(folder, stage):
    common.warm()
    torch.set_num_threads(1)
    if stage == "fit":
        _MODELS["V2"] = specialist.load(folder / "V2.pt").eval()
    else:
        _MODELS["V4"] = equal_windows.load(folder / "V4.pt").eval()
        _MODELS["V5"] = selective_train.load(folder / "V5.pt").eval()
        fine_windows._warm()


def locations(base, obs):
    return specialist.locations(
        base["code"], obs["center_mm"], float(obs["pitch_mm"]), base["tilt"]
    )


def fit(obs, code):
    """No posed mesh or reference enters this process. Persist the request before scoring."""
    scene = type_search.Scene(obs)
    draft, repair = edits.continuous(scene, code, POLICY["numeric"])
    if draft is None:
        return dict(failure="unfit")
    alternatives, weak = edits.alternatives(scene, draft)
    base = dict(code=draft.code, tilt=draft.tilt)
    native = specialist.predict(_MODELS["V2"], obs, **base)
    windows = locations(base, obs)
    choice = rescan.request(draft.code, windows, native, float(obs["pitch_mm"]))
    result = dict(
        base=base,
        native=native,
        repair=repair,
        alternatives=alternatives,
        weak=weak,
        windows=len(windows),
        choice=choice,
        failure=None,
    )

    # Preserve the baseline even if the second exposure fails.
    result["decision"] = edit(scene, draft, result, native, {})
    return result


def route(scene, final, signals, inspections):
    key = detail_panel.binding(final.code)
    if key not in inspections:
        mode = POLICY["verifier"]
        view = scan_screen.measure(scene, final, modes=(mode,), dropout_aware=True)
        passed = view["supported_verifiers"][mode] == "pass"
        guard = passed and mouth_guard.measure(scene, final, view)["reason"] == "pass"
        veto = scan_reliability.measure(scene, final, view)["reason"] if guard else None
        inspections[key] = view, guard, veto
    view, guard, veto = inspections[key]
    allowed = guard and return_policy.route(dict(signals, inspection=view), POLICY) == "return"
    return dict(
        code=final.code,
        verified=dict(guard=guard, reliable=guard and veto == "pass"),
        returned=dict(guard=allowed, reliable=allowed and veto == "pass"),
        veto=veto,
    )


def edit(scene, base, fit_row, scores, inspections):
    records = fit_row["alternatives"] + edits.proposals(scene, base, scores)
    picked = edits.choose(records, POLICY["edits"])
    final, conflict = edits.apply(scene, base, records, picked)
    signals = edits.signals(
        scores,
        fit_row["repair"],
        conflict,
        False,
        fit_row["weak"],
        final.code,
        float(scene.obs["pitch_mm"]),
    )
    return route(scene, final, signals, inspections)


def decide(obs, fit_row, posteriors):
    """Use the original decision where the acquisition policy takes no action."""
    inspections, decisions = {}, {"native": fit_row["decision"]}
    scene = type_search.Scene(obs)
    base = None
    for arm, scores in posteriors.items():
        if scores is posteriors["native"]:
            decisions[arm] = decisions["native"]
            continue
        if scores is None:
            continue
        if base is None:
            base = scene.render(**fit_row["base"])
        try:
            decisions[arm] = edit(scene, base, fit_row, scores, inspections)
        except (ValueError, RuntimeError, ArithmeticError):
            # Leave this arm missing for explicit failure accounting.
            continue
    return decisions


def propose(obs, fitted, acquire, controls):
    native = {int(i): row for i, row in fitted["native"].items()}
    windows = locations(fitted["base"], obs)
    require(len(windows) == fitted["windows"], "changed fitted windows")
    scores = selective_capture.policies(
        native, windows, fitted["choice"], acquire, _MODELS, controls=controls
    )
    return decide(obs, fitted, scores)


def types(truth, code, pitch):
    matched = dict(specialist._matches(truth, code))
    counts = {}
    for i, block in surface_fit._blocks(truth or []):
        row = block[0]
        if 4 <= resolution.minor_span(row) / pitch < 8:
            pair = counts.setdefault(opening_choice.family(row[0]), [0, 0])
            pair[0] += int(i in matched and row[0] == code[matched[i]][0])
            pair[1] += 1
    return counts


def grade(decisions, base, truth, target, pitch):
    """Score only after all returns are decided. Share grades for identical programs."""
    grades, arms = {}, {}
    for name, decision in decisions.items():
        code = decision["code"]
        key = detail_panel.binding(code)
        if key not in grades or (
            grades[key]["geometry_v3"] is None and decision["verified"]["guard"]
        ):
            grades[key] = prior.grade(truth, code, target, decision["verified"]["guard"])
        item = grades[key]
        final = code if item["executable"] else None
        arms[name] = dict(
            **decision,
            failure=specialist_study.scorer_failure(item),
            complete=item["complete"],
            exact=item["exact"],
            geometry_v3=item["geometry_v3"],
            openings=resolution.opening_scores(truth, None, final, pitch, None),
            types=types(truth, final, pitch),
        )
    before = grades.get(detail_panel.binding(base)) or prior.grade(truth, base, None, False)
    return dict(
        arms=arms, continuous=before["complete"], failure=specialist_study.scorer_failure(before)
    )


def failed(truth, pitch, reason, controls):
    arm = dict(
        failure=reason,
        complete=0,
        exact=0,
        geometry_v3=None,
        verified=dict(guard=False, reliable=False),
        returned=dict(guard=False, reliable=False),
        openings=resolution.opening_scores(truth, None, None, pitch, None),
        types=types(truth, None, pitch),
        code=None,
        veto=None,
    )
    names = ("native", "selective", "previous", "blanket") if controls else ("native", "selective")
    return dict(arms=dict.fromkeys(names, arm), continuous=0, failure=reason)


def compute(obs, meta, posed, index, fitted, failure):
    pitch = float(obs["pitch_mm"])
    name, truth = meta["panel"], meta["truth"]
    controls = name == "test"
    if failure:
        return failed(truth, pitch, failure, controls)
    acquire = selective_capture.simulator(
        posed, obs, name, panel.seed(name, index), meta["noise_mm"], meta["dropout"]
    )
    reason = "rescan failure"
    if not fitted["windows"] or (not controls and fitted["choice"] is None):
        decisions = {}
    else:
        try:
            decisions = deadline.bounded(120, propose, obs, fitted, acquire, controls)
        except (TimeoutError, RuntimeError) as error:
            reason = type(error).__name__
            decisions = {}
    decisions["native"] = fitted["decision"]
    if fitted["choice"] is None:
        decisions["selective"] = decisions["native"]
        if controls:
            decisions["previous"] = decisions["native"]
    if controls and not fitted["windows"]:
        decisions["blanket"] = decisions["native"]
    result = grade(decisions, fitted["base"]["code"], truth, posed, pitch)
    if len(decisions) != (4 if controls else 2):
        for name, arm in failed(truth, pitch, reason, controls)["arms"].items():
            result["arms"].setdefault(name, arm)
    return result


def evaluate(job):
    root, stage, path, key, proof, pred, fitted, seed = job

    def one(interrupted):
        meta, obs, posed = detail_panel.read(root, key, proof["sha"])
        failure = "interrupted" if interrupted else pred["failure"]
        if stage == "fit":
            if failure or not pred["raw"]:
                return dict(failure=failure or "undecoded")
            try:
                return deadline.bounded(240, fit, obs, pred["raw"])
            except (TimeoutError, RuntimeError) as error:
                return dict(failure=type(error).__name__)
        index = int(key.rsplit("-", 1)[1])
        result = compute(obs, meta, posed, index, fitted, failure or fitted["failure"])
        return dict(
            **result,
            seed=seed,
            panel=meta["panel"],
            index=index,
            group=meta["group"],
            raw_exact=pred["raw_score"]["exact"],
            executable=pred["raw_score"]["executable"],
            raw_failure=pred["raw_score"].get("failure"),
            windows=fitted.get("windows", 0),
            selected=int(fitted.get("choice") is not None),
        )

    prior.attempt(path, proof, one)


def checked(path, proof, hashes):
    result = common.read_unique(path)
    require(
        common.digest(path) == hashes[path.stem]
        and path.with_suffix(".claim").read_text()
        == result["binding"]
        == detail_panel.binding(proof),
        "changed claimed outcome",
    )
    return result


def jobs(root, label, split, stage):
    folder = root / "predictions" / label
    receipt = common.read_unique(folder / (split + ".receipt"))
    files, proof = raw.authorize(root, split, label, receipt["device"], protocol=panel)
    require(
        receipt == dict(**proof, label=label, split=split, panel=detail_panel.binding(files)),
        "changed prediction receipt",
    )
    base = root / "fit" / label
    if stage == "score":
        hashes = common.read_unique(base / (split + ".hashes"))
        require(set(files) == set(hashes), "missing fits")
        gate = root / "sensor.json"
        require(common.read_unique(gate) == sensor(root), "changed rescan model")
        seal = common.digest(gate)
    for key, pred in zip(files, raw.full_rows(folder, files, proof), strict=True):
        name = key + ".json"
        identity = dict(**proof, sha=files[key], prediction=common.digest(folder / name))
        fitted = None
        if stage == "score":
            fitted = checked(base / name, identity, hashes)
            identity.update(fit=hashes[key], sensor=seal)
        path = root / stage / label / name
        yield root, stage, path, key, identity, pred, fitted, int(label[-4:])


def process(root, label, split, stage, workers):
    folder = root / stage / label
    common.folder(folder)
    paths = {}
    if stage == "score":
        require(common.read_unique(root / "sensor.json") == sensor(root), "sensor not locked")
    with (folder / (split + ".lock")).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for _ in common.pooled(
            evaluate,
            jobs(root, label, split, stage),
            workers,
            initialize,
            (root / "specialist", stage),
        ):
            pass
        for p, i in panel.plan(split):
            key = detail_panel.key(p, i)
            paths[key] = common.digest(folder / (key + ".json"))
        common.freeze(folder / (split + ".hashes"), paths)


def rows(root):
    require(common.read_unique(root / "selection.json") == protocol(root), "changed plan")
    for label in LABELS:
        for split in panel.GROUPS:
            hashes = common.read_unique(root / "score" / label / (split + ".hashes"))
            require(
                set(hashes) == {detail_panel.key(p, i) for p, i in panel.plan(split)},
                "incomplete scores",
            )
            for _, _, path, key, proof, pred, fitted, seed in jobs(root, label, split, "score"):
                row = checked(path, proof, hashes)
                require(
                    row["seed"] == seed
                    and row["panel"] == pred["panel"]
                    and detail_panel.key(row["panel"], row["index"]) == key
                    and row["executable"] == pred["raw_score"]["executable"]
                    and row["raw_exact"] == pred["raw_score"]["exact"]
                    and row["windows"] == fitted.get("windows", 0)
                    and row["selected"] == int(fitted.get("choice") is not None),
                    "changed score identity",
                )
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("lock", "predict", "fit", "sensor", "score", "verify"))
    parser.add_argument("--seed", type=int, choices=[int(s[-4:]) for s in LABELS])
    parser.add_argument("--split", choices=panel.GROUPS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    start = time.monotonic()
    if args.stage == "lock":
        select_aperture.split_check(root, protocol=panel)
        common.freeze(root / "selection.json", protocol(root))
    elif args.stage == "verify":
        print("Verified attempts", sum(1 for _ in rows(root)))
    else:
        require(common.read_unique(root / "selection.json") == protocol(root), "changed plan")
        if args.stage == "sensor":
            selective_train.verify(
                root, root / "cloud/crops.npz", paired=root / "previous/specialist/windows.json"
            )
            common.freeze(root / "sensor.json", sensor(root))
        else:
            require(args.seed and args.split and args.workers > 0, "missing run arguments")
            label = next(s for s in LABELS if int(s[-4:]) == args.seed)
            if args.stage == "predict":
                raw.predict(root, args.split, label, args.device, args.workers, protocol=panel)
            else:
                process(root, label, args.split, args.stage, args.workers)
    print(args.stage, args.split, args.seed, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
