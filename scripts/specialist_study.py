"""Private local fitting, edit replay and one locked Gen-62 confirmation."""

import argparse
from collections import Counter, defaultdict
import fcntl
import os
from pathlib import Path
import time

from formacad.data import readable
from formacad.eval import resolution
from formacad.inspect import scan_screen
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from formacad.models import opening_specialist
from formacad.solvers import opening_choice, specialist_edits as edits, type_search
from scripts import aperture_predict as raw, aperture_study, check_readability as common
from scripts import detail_panel, numeric_gates, specialist_panel as panel

_MODEL = None


def initialize(weights):
    global _MODEL
    common.warm()
    if weights:
        import torch

        torch.set_num_threads(1)
        _MODEL = opening_specialist.load(weights)


def prefit(scene, code, enabled, saved):
    base, repair = edits.continuous(scene, code, enabled, saved)
    if base is None:
        return dict(base=dict(code=None, tilt=None), failure="unfit")
    records, weak = edits.alternatives(scene, base)
    return dict(
        base=dict(code=base.code, tilt=base.tilt), records=records, weak=weak, repair=repair
    )


def assess(scene, draft, truth, target, modes):
    inspection = scan_screen.measure(scene, draft, modes=modes, dropout_aware=True)
    geometry = any("pass" in inspection[k].values() for k in ("verifiers", "supported_verifiers"))
    grade = aperture_study.grade(truth, draft.code, target, geometry)
    return dict(code=draft.code, inspection=inspection, **grade)


def replay(scene, state, truth, target, options, modes):
    base = scene.render(**state["base"])
    pitch = float(scene.obs["pitch_mm"])
    scores = opening_specialist.predict(_MODEL, scene.obs, base.code, base.tilt)
    records = state["records"] + edits.proposals(scene, base, scores)
    variants, cache, index = [], {}, {}
    for option in options:
        picked = edits.choose(records, option)
        if picked not in cache:
            draft, conflict = edits.apply(scene, base, records, picked)
            removed = any(records[j]["action"] in ("remove", "none") for j in picked)
            flags = edits.signals(
                scores, state["repair"], conflict, removed, state["weak"], draft.code, pitch
            )
            grade = assess(scene, draft, truth, target, modes)
            cache[picked] = len(variants)
            variants.append(
                dict(
                    **grade,
                    **flags,
                    actions=[records[j]["action"] for j in picked] if not conflict else [],
                )
            )
        index[edits.key(option)] = cache[picked]
    probe = opening_specialist.probe(truth, base.code, scores, pitch)
    return dict(variants=variants, index=index, probe=probe)


def failed(reason, options):
    empty = dict(
        code=None,
        inspection=scan_screen.failure(dropout_aware=True),
        exact=0,
        executable=0,
        complete=0,
        geometry_v3=None,
        mandatory=True,
        uncertain=[],
        confidence=0.0,
        other=0.0,
        actions=[],
    )
    return dict(
        failure=reason, variants=[empty], index={edits.key(o): 0 for o in options}, probe=[]
    )


def compute(obs, pred, meta, target, config, saved):
    stage, split = config["stage"], config["split"]
    scene = type_search.Scene(obs)
    if stage == "fitted":
        return prefit(scene, pred["raw"], config["numeric"], saved)
    policy = config["policy"]
    options = choices(policy, split)
    if stage == "fits":
        saved = prefit(scene, pred["raw"], config["numeric"], None)
    if saved.get("failure"):
        return failed(saved["failure"], options)
    modes = (policy["verifier"],) if policy else scan_screen.VERIFIERS
    return replay(scene, saved, meta["truth"], target, options, modes)


def choices(policy, split):
    if policy:
        return [dict(change=None, none=None, extra=[]), policy["edits"]]
    require(split in ("dev", "devscope"), "development only")
    return list(edits.variants())


def by_family(truth, code):
    groups = readable.split(truth or [])[1]
    matches = resolution._matches(groups, readable.split(code or [])[1])
    counts = defaultdict(Counter)
    for i, block in enumerate(groups):
        k = block[0][0]
        counts[opening_choice.family(k)].update(
            n=1, found=int(i in matches), right=int(i in matches and matches[i][0] == k)
        )
    return dict(counts)


def option(row, selection):
    return row["variants"][row["index"][edits.key(selection)]]


def scorer_failure(selected):
    return (
        selected.get("failure") or selected.get("typed_failure") or selected.get("geometry_failure")
    )


def final(row, policy, meta, pred, pitch):
    from formacad.eval import return_policy

    selected = option(row, policy["edits"])
    verdict = return_policy.route(selected, policy)
    field = "supported_verifiers" if policy["supported"] else "verifiers"
    verified = selected["inspection"][field][policy["verifier"]] == "pass"
    code = selected["code"] if selected["executable"] else None
    truth = meta["truth"]
    summary = dict(
        continuous={k: row["variants"][0][k] for k in ("complete", "exact")},
        final=dict(
            complete=selected["complete"],
            exact=selected["exact"],
            geometry_v3=selected["geometry_v3"],
            decision=verdict,
            verified=verified,
            actions=selected["actions"],
        ),
        openings=resolution.opening_scores(
            truth, pred["decoded_first"], code, pitch, pred["proposals"]
        ),
        families=by_family(truth, code),
        probe=row["probe"],
        failure=pred.get("failure") or row.get("failure") or scorer_failure(selected),
    )
    if meta["panel"] in panel.DIAGNOSTIC:
        summary["first"] = selected["inspection"][field][policy["verifier"]]
    return summary


def evaluate(job):
    root, label, name, sha, config, proof = job
    stage, split = config["stage"], config["split"]
    path = root / stage / label / (name + ".json")
    predpath = root / "predictions" / label / (name + ".json")
    pred = common.read_unique(predpath)
    require(pred["sha"] == sha and all(pred[k] == v for k, v in proof.items()), "prediction drift")
    saved = None
    dependency = None
    if stage == "replay" or (stage == "fitted" and split == "dev"):
        prior = "numeric" if stage == "fitted" else "fitted"
        source = root / prior / label / path.name
        saved = common.read_unique(source)
        require(
            saved["sha"] == sha and saved["prediction"] == common.digest(predpath),
            "fit not from this prediction",
        )
        dependency = common.digest(source)
    identity = dict(
        sha=sha,
        prediction=common.digest(predpath),
        dependency=dependency,
        receipt=detail_panel.binding(config),
    )
    claim = path.with_suffix(".claim")
    confirmation = split in raw.CONFIRM
    if confirmation and claim.exists():
        require(claim.read_text() == detail_panel.binding(identity), "changed specialist claim")
    if path.exists():
        require(not confirmation or claim.exists(), "orphan confirmation")
        existing = common.read_unique(path)
        require(all(existing[k] == v for k, v in identity.items()), "changed fit binding")
        return
    meta, obs, target = detail_panel.read(root, name, sha)
    common.cool()
    interrupted = confirmation and claim.exists()
    if confirmation and not interrupted:
        raw.synced_claim(claim, detail_panel.binding(identity))
    try:
        if interrupted:
            row = failed("interrupted", choices(config["policy"], split))
        else:
            row = deadline.bounded(240, compute, obs, pred, meta, target, config, saved)
    except (TimeoutError, RuntimeError) as exc:
        if stage == "fitted":
            row = dict(base=dict(code=None, tilt=None), failure=type(exc).__name__)
        else:
            row = failed(type(exc).__name__, choices(config["policy"], split))
    if stage == "fits":
        row = final(row, config["policy"], meta, pred, float(obs["pitch_mm"]))
    common.freeze(
        path,
        dict(**identity, panel=meta["panel"], group=meta["group"], raw=pred["raw_score"], **row),
    )
    if confirmation:
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def inputs_for(root, label, split):
    folder = root / "predictions" / label
    receipt = common.read_unique(folder / (split + ".receipt"))
    inputs, proof = raw.authorize(root, split, label, receipt["device"], protocol=panel)
    require(
        receipt == dict(**proof, label=label, split=split, panel=detail_panel.binding(inputs)),
        "changed inference source",
    )
    return inputs, proof


def development_source():
    paths = [
        Path(__file__),
        Path(edits.__file__),
        Path(scan_screen.__file__),
        Path(opening_specialist.__file__),
        Path(aperture_study.__file__),
    ]
    return detail_panel.binding([numeric_gates.binding(), *(common.digest(p) for p in paths)])


def check_development(root, label, config):
    family = "P2" if label in raw.BASE else "T1"
    numeric = common.read_unique(root / "numeric" / (family + ".json"))["enabled"]
    policy = {}
    if config["split"] == "diagnosis":
        policy = common.read_unique(root / "gates" / (family + ".json"))["policy"]
    weights = None
    if config["stage"] != "fitted":
        probe = common.read_unique(root / "specialist/probe.json")
        weights = common.digest(root / "specialist" / (probe["selected"] + ".pt"))
        require(weights == probe["weights"], "changed probe")
    require(
        config["numeric"] == numeric
        and config["study"] == development_source()
        and config["weights"] == weights
        and config["policy"] == policy,
        "changed development scorer or model",
    )


def rows_for(root, label, split, stage="fits"):
    folder = root / stage / label
    config = common.read_unique(folder / (split + ".receipt"))
    inputs, proof = inputs_for(root, label, split)
    require(
        config["inputs"] == detail_panel.binding(inputs)
        and config["proof"] == proof
        and config["stage"] == stage
        and config["split"] == split,
        "study drift",
    )
    if split in raw.CONFIRM:
        lock = common.read_unique(root / "selection.json")
        require(
            config["policy"] == lock["policies"][label]
            and config["study"] == lock["study"]
            and config["weights"] == lock["specialist"],
            "wrong confirmation policy",
        )
    else:
        check_development(root, label, config)
    pred = root / "predictions" / label
    hashes = common.read_unique(folder / (split + ".hashes"))
    require(set(hashes) == set(inputs), "missing scores")
    digest = detail_panel.binding(config)
    for name, prediction in zip(inputs, raw.full_rows(pred, inputs, proof), strict=True):
        path = folder / (name + ".json")
        row = common.read_unique(path)
        if split in raw.CONFIRM:
            claim = path.with_suffix(".claim")
            identity = {k: row[k] for k in ("sha", "prediction", "dependency", "receipt")}
            require(claim.read_text() == detail_panel.binding(identity), "unbound specialist")
        require(
            row["sha"] == prediction["sha"]
            and row["receipt"] == digest
            and row["prediction"] == common.digest(pred / path.name)
            and hashes[name] == common.digest(path),
            "unbound fit",
        )
        yield row


def run(root, label, split, stage, workers):
    start = time.monotonic()
    family = "P2" if label in raw.BASE else "T1"
    require(workers > 0 and split != "train", "invalid study")
    numeric = common.read_unique(root / "numeric" / (family + ".json"))["enabled"]
    policy = {}
    weights = None
    if split in raw.CONFIRM:
        from scripts.select_specialist import verify_lock

        lock = verify_lock(root)
        require(stage == "fits", "no confirmation replay")
        policy = lock["policies"][label]
        study = lock["study"]
        require(numeric == policy["numeric"], "wrong numeric policy")
    else:
        require(not (root / "selection.json").exists(), "development closed")
        require((stage == "fits") == (split == "diagnosis"), "wrong development stage")
        if split == "diagnosis":
            policy = common.read_unique(root / "gates" / (family + ".json"))["policy"]
        study = development_source()
    if stage != "fitted":
        probe = common.read_unique(root / "specialist/probe.json")
        weights = root / "specialist" / (probe["selected"] + ".pt")
        require(common.digest(weights) == probe["weights"], "wrong specialist")
        if split in raw.CONFIRM:
            require(probe["weights"] == lock["specialist"], "specialist changed")
    inputs, proof = inputs_for(root, label, split)
    folder = root / stage / label
    common.folder(folder)
    config = dict(
        stage=stage,
        split=split,
        proof=proof,
        inputs=detail_panel.binding(inputs),
        study=study,
        numeric=numeric,
        policy=policy,
        weights=common.digest(weights) if weights else None,
    )
    with (folder / (split + ".lock")).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        common.freeze(folder / (split + ".receipt"), config)
        jobs = ((root, label, k, v, config, proof) for k, v in inputs.items())
        for _ in common.pooled(evaluate, jobs, workers, initialize, (weights,)):
            pass
        hashes = {k: common.digest(folder / (k + ".json")) for k in inputs}
        common.freeze(folder / (split + ".hashes"), hashes)
        failures = sum(bool(r.get("failure")) for r in rows_for(root, label, split, stage))
        duration = time.monotonic() - start
        if not (folder / (split + ".time")).exists():
            common.freeze(folder / (split + ".time"), dict(seconds=duration, failures=failures))
        print(stage, split, len(inputs), failures, round(duration, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("fitted", "replay", "fits"))
    parser.add_argument("split", choices=("dev", "devscope", "diagnosis", "test", "shift"))
    parser.add_argument("label", choices=(*raw.BASE, raw.T1))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.label, args.split, args.stage, args.workers)


if __name__ == "__main__":
    main()
