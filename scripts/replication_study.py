"""One local, paired P2/T1 comparison with a common policy and three verifier arms.

Freeze the cohort before the first forward. Bind each checkpoint once on arrival
so existing seeds can run while the two new training jobs finish. The additional
sensor study consumes frozen continuous drafts and cannot change returned parts.
"""

import argparse
import fcntl
import os
from pathlib import Path
import time

from formacad.eval import resolution, return_policy
from formacad.inspect import scan_screen
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from formacad.models import opening_specialist
from formacad.solvers import specialist_edits as edits, type_search
from scripts import (
    aperture_predict as raw,
    aperture_study,
    check_detail,
    check_readability as common,
    detail_panel,
    replication_panel as panel,
    specialist_study,
)

LABELS = (*raw.BASE, *(raw.T1[:-1] + str(i) for i in range(3)))
# Gen-62's development-selected T1 policy. All models receive exactly the same edits.
POLICY = dict(
    confidence=0.5,
    edits=dict(change=0.85, extra=["step_sibling", "count"], none=None),
    numeric=["through_outline"],
    other=1,
    questions=["tiny_step"],
    supported=True,
    thresholds=dict(radial=6, s1=0.3),
    verifier="offset",
)
MODES = ("legacy", "supported", "guard")
_NATIVE = None


def source():
    root = Path(__file__).resolve().parents[1]
    paths = list((root / "formacad").rglob("*.py"))
    for name in (
        "aperture_predict",
        "aperture_study",
        "aperture_panel",
        "specialist_study",
        "detail_panel",
        "specialist_panel",
        "check_readability",
        "replication_panel",
        "replication_study",
        "check_detail",
        "scope_geometry",
        "robust_panel",
        "train_detail",
        "replication_train",
        "select_aperture",
        "check_aperture_release",
        "report_replication",
    ):
        paths.append(root / "scripts" / (name + ".py"))
    return detail_panel.binding({str(p.relative_to(root)): common.digest(p) for p in paths})


def protocol(root):
    checks = common.read_unique(root / "checks/splits.json")
    require(
        checks["captures"] == sum(panel.SIZE.values())
        and checks["designs"] == 192000 + panel.SIZE["test"] + panel.SIZE["ordinary"]
        and checks["scope_shapes"] == sum(panel.SIZE[s] for s in panel.SCOPE)
        and common.read_unique(root / "generator.json")
        == dict(source=common.digest(Path(panel.__file__)), size=panel.SIZE),
        "wrong replication panel",
    )
    for split in panel.GROUPS:
        files = common.read_unique(root / (split + ".json"))
        require(
            set(files) == {detail_panel.key(p, i) for p, i in panel.plan(split)}
            and detail_panel.binding(files) == checks["panels"][split],
            "changed capture release",
        )
    native = common.digest(root / "specialist/V2.pt")
    report = common.read_unique(root / "specialist/V2.json")
    parent = common.read_unique(root / "parent.json")
    require(
        report["weights"] == native == parent["specialist"]
        and report["examples"] == 696957
        and parent["policies"][raw.T1] == POLICY
        and set(parent["models"]) == set(LABELS[:4]),
        "unexpected Gen-62 reference",
    )
    return dict(
        original=parent["models"],
        training=check_detail.train_digest(root, 192000),
        panels=checks["panels"],
        checks=common.digest(root / "checks/splits.json"),
        specialist=native,
        predictor=detail_panel.binding(
            dict(raw=raw.source(), panels=common.digest(Path(panel.__file__)))
        ),
        cohort=list(LABELS),
        policy=POLICY,
        study=source(),
    )


def bind(root, label, *, create=False):
    """Use one independent immutable selection namespace per predeclared seed."""
    manifest = common.read_unique(root / "selection.json")
    require(label in LABELS and manifest == protocol(root), "changed study protocol")
    weights = root / "models" / (label + ".pt")
    digest = common.digest(weights)
    require(manifest["original"].get(label, digest) == digest, "changed original checkpoint")
    report = common.read_unique(weights.with_suffix(".json"))
    require(
        report["sha256"] == manifest["training"]
        and report["schedule"] == "warmup-cosine-zero"
        and report["steps"] == 37500
        and report["batch_size"] == report["microbatch"] == 64
        and report["defects"]
        and not report.get("parent_sha256")
        and label == f"defect-{report['arm']}-192000-2400000-{report['seed']}",
        "not an independent matched schedule",
    )
    run = root / "seeds" / label
    selection = dict(
        **manifest,
        models={label: digest},
        policies={label: POLICY},
        allowed={label: list(panel.GROUPS)},
        ordinary_only=[],
    )
    if create:
        common.folder(run)
    for name in ("panel", "train", "models", *(s + ".json" for s in panel.GROUPS)):
        link = run / name
        if create and not link.exists():
            link.symlink_to((root / name).resolve(strict=True))
        require(link.samefile(root / name), "changed input link")
    if create:
        common.freeze(run / "selection.json", selection)
    require(common.read_unique(run / "selection.json") == selection, "changed model lock")
    return run


def initialize(weights):
    global _NATIVE
    import torch

    common.warm()
    torch.set_num_threads(1)
    _NATIVE = opening_specialist.load(weights).eval()


def decisions(signals, veto):
    """Never use reference labels or geometry grades to route a proposal."""
    verified, returned = {}, {}
    view = signals["inspection"]
    for mode, field in (("legacy", "verifiers"), ("supported", "supported_verifiers")):
        policy = dict(POLICY, supported=mode == "supported")
        verified[mode] = view[field][policy["verifier"]] == "pass"
        returned[mode] = return_policy.route(signals, policy) == "return"
    verified["guard"] = verified["supported"] and not veto
    returned["guard"] = returned["supported"] and not veto
    return verified, returned


def failed(reason):
    return dict(
        failure=reason,
        continuous=0,
        exact=0,
        complete=0,
        geometry_v3=None,
        verified=dict.fromkeys(MODES, False),
        returned=dict.fromkeys(MODES, False),
        base=None,
        final=None,
        scores={},
        guard="unavailable",
    )


def propose(obs, code):
    from formacad.inspect import mouth_guard

    scene = type_search.Scene(obs)
    base, repair = edits.continuous(scene, code, POLICY["numeric"])
    if base is None:
        return failed("unfit")
    alternatives, weak = edits.alternatives(scene, base)
    scores = opening_specialist.predict(_NATIVE, obs, base.code, base.tilt)
    records = alternatives + edits.proposals(scene, base, scores)
    picked = edits.choose(records, POLICY["edits"])
    final, conflict = edits.apply(scene, base, records, picked)
    signals = edits.signals(
        scores, repair, conflict, False, weak, final.code, float(obs["pitch_mm"])
    )
    mode = POLICY["verifier"]
    inspection = scan_screen.measure(scene, final, modes=(mode,), dropout_aware=True)
    signals["inspection"] = inspection
    guard = "unsupported"
    if inspection["supported_verifiers"][mode] == "pass":
        guard = mouth_guard.measure(scene, final, inspection)["reason"]
    verified, returned = decisions(signals, guard != "pass")
    return dict(
        proposal=final.code,
        verified=verified,
        returned=returned,
        base=dict(code=base.code, tilt=base.tilt),
        scores=scores,
        alternatives=alternatives,
        guard=guard,
        signals=signals,
    )


def grade(truth, code, target, verify):
    try:
        return deadline.bounded(90, aperture_study.grade, truth, code, target, verify)
    except (TimeoutError, RuntimeError) as exc:
        # Keep positive routing decisions in both risk denominators on a scorer crash.
        return dict(
            failure=type(exc).__name__,
            executable=0,
            exact=0,
            complete=0,
            geometry_v3=0 if verify else None,
        )


def compute(obs, code, truth, target):
    result = deadline.bounded(240, propose, obs, code)
    if result.get("failure"):
        return result
    candidate = result.pop("proposal")
    start = result["base"]["code"]
    final = grade(truth, candidate, target, any(result["verified"].values()))
    before = final if start == candidate else grade(truth, start, None, False)
    return dict(
        **result,
        failure=specialist_study.scorer_failure(final) or specialist_study.scorer_failure(before),
        continuous=before["complete"],
        exact=final["exact"],
        complete=final["complete"],
        geometry_v3=final["geometry_v3"],
        final=candidate if final["executable"] else None,
    )


def attempt(path, identity, task):
    """A spent claim without a result is an interrupted attempt, never a retry."""
    claim = path.with_suffix(".claim")
    digest = detail_panel.binding(identity)
    if claim.exists():
        require(claim.read_text() == digest, "changed attempt")
        if path.exists():
            require(common.read_unique(path)["binding"] == digest, "changed result")
            return
        interrupted = True
    else:
        require(not path.exists(), "orphan result")
        common.cool()
        raw.synced_claim(claim, digest)
        interrupted = False
    result = task(interrupted)
    common.freeze(path, dict(binding=digest, **result))
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def evaluate(job):
    run, label, key, sha, proof = job
    predpath = run / "predictions" / label / (key + ".json")
    path = run / "fits" / (key + ".json")
    pred = common.read_unique(predpath)
    require(all(pred[k] == v for k, v in proof.items()) and pred["sha"] == sha, "wrong prediction")
    identity = dict(**proof, sha=sha, prediction=common.digest(predpath))

    def one(interrupted):
        meta, obs, target = detail_panel.read(run, key, sha)
        if interrupted or pred.get("failure"):
            result = failed("interrupted" if interrupted else pred["failure"])
        else:
            try:
                result = compute(obs, pred["raw"], meta["truth"], target)
            except (TimeoutError, RuntimeError) as exc:
                result = failed(type(exc).__name__)
        openings = resolution.opening_scores(
            meta["truth"],
            pred["decoded_first"],
            result["final"],
            float(obs["pitch_mm"]),
            pred["proposals"],
        )
        return dict(
            **result,
            openings=openings,
            seed=int(label[-4:]),
            panel=meta["panel"],
            index=int(key.rsplit("-", 1)[1]),
            group=meta["group"],
            raw_exact=pred["raw_score"]["exact"],
            executable=pred["raw_score"]["executable"],
            raw_failure=pred["raw_score"].get("failure"),
        )

    attempt(path, identity, one)


def inputs(run, label, split):
    folder = run / "predictions" / label
    receipt = common.read_unique(folder / (split + ".receipt"))
    files, proof = raw.authorize(run, split, label, receipt["device"], protocol=panel)
    require(
        receipt == dict(**proof, label=label, split=split, panel=detail_panel.binding(files)),
        "changed prediction receipt",
    )
    return files, proof


def fit(root, label, split, workers):
    run = bind(root, label)
    folder = run / "fits"
    common.folder(folder)
    files, proof = inputs(run, label, split)
    with (folder / (split + ".lock")).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = ((run, label, k, v, proof) for k, v in files.items())
        for _ in common.pooled(evaluate, jobs, workers, initialize, (root / "specialist/V2.pt",)):
            pass
        common.freeze(
            folder / (split + ".hashes"), {k: common.digest(folder / (k + ".json")) for k in files}
        )


def checked(run, label, split):
    folder = run / "fits"
    pred = run / "predictions" / label
    files, proof = inputs(run, label, split)
    hashes = common.read_unique(folder / (split + ".hashes"))
    require(set(hashes) == set(files), "incomplete fits")
    for key, prediction in zip(files, raw.full_rows(pred, files, proof), strict=True):
        path = folder / (key + ".json")
        row = common.read_unique(path)
        binding = detail_panel.binding(
            dict(**proof, sha=files[key], prediction=common.digest(pred / path.name))
        )
        require(
            common.digest(path) == hashes[key]
            and row["binding"] == path.with_suffix(".claim").read_text() == binding
            and row["seed"] == int(label[-4:])
            and row["panel"] == prediction["panel"]
            and detail_panel.key(row["panel"], row["index"]) == key
            and prediction["raw_score"]["exact"] == row["raw_exact"]
            and prediction["raw_score"]["executable"] == row["executable"],
            "unbound fit",
        )
        yield row


def rows(root):
    for label in LABELS:
        run = bind(root, label)
        for split in panel.GROUPS:
            yield from checked(run, label, split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("lock", "predict", "fit", "verify"))
    parser.add_argument("--seed", type=int, choices=[int(s[-4:]) for s in LABELS])
    parser.add_argument("--split", choices=panel.GROUPS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    common.folder(root)
    start = time.monotonic()
    if args.stage == "lock":
        from scripts import select_aperture
        from formacad.inspect import mouth_guard

        require(callable(mouth_guard.measure), "guard unavailable")
        select_aperture.split_check(root, protocol=panel)
        common.freeze(root / "selection.json", protocol(root))
    elif args.stage == "verify":
        print("Verified attempts", sum(1 for _ in rows(root)))
    else:
        require(args.seed and args.split and args.workers > 0, "missing run arguments")
        label = next(s for s in LABELS if int(s[-4:]) == args.seed)
        if args.stage == "predict":
            run = bind(root, label, create=True)
            raw.predict(run, args.split, label, args.device, args.workers, protocol=panel)
        else:
            fit(root, label, args.split, args.workers)
    print(args.stage, args.split, args.seed, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
