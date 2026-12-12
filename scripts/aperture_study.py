"""Fit learned Gen-61 drafts locally and bind each gate to its own checkpoint."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from functools import partial
import inspect
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from formacad.eval import geometry_v3, opening_evidence, resolution, scan_frame
from formacad.inspect import scan_screen
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from formacad.solvers import gated_search, opening_choice
from scripts import aperture_panel as panel, aperture_predict, calibrate_screen
from scripts import check_readability as common, detail_panel


def source():
    root = Path(__file__).resolve().parents[1]
    paths = [
        *root.joinpath("formacad").rglob("*.py"),
        *[
            Path(inspect.getfile(m)).resolve()
            for m in (aperture_predict, panel, calibrate_screen, detail_panel, common)
        ],
        Path(__file__).resolve(),
        root / "scripts/scope_geometry.py",
    ]
    return detail_panel.binding({str(p.relative_to(root)): common.digest(p) for p in paths})


def empty_option(info):
    return dict(
        code=info.get("continuous"),
        verified=False,
        mandatory=[],
        uncertain=[],
        inspection=scan_screen.failure(),
    )


def grade(truth, code, target, need_geometry):
    """Run v3 for every possibly verified draft, including those withheld by a question."""
    if need_geometry:
        return geometry_v3.grade(truth, code, target)
    score = dict(executable=0, exact=0, complete=0, geometry_v3=None)
    if code is None:
        return score
    try:
        shape = program.build(code)
        score["executable"] = 1
        if truth:
            diff = scan_frame.errors(truth, code)
            score["exact"] = int(diff is not None)
            if diff is not None and scan_frame.close(diff):
                with TemporaryDirectory() as tmp:
                    program.reopen(shape, Path(tmp) / "check.step")
                score["complete"] = 1
    except Exception as exc:
        score["failure"] = type(exc).__name__
    return score


def routed(option, policy):
    evidence = option["inspection"]
    asks = bool(opening_choice.questions(option, policy["questions"]))
    mode, thresholds = policy["verifier"], policy["thresholds"]
    return dict(
        **option["grade"],
        decision=scan_screen.route(evidence, asks, dict(verifier=mode, thresholds=thresholds)),
        decision_before_scope=scan_screen.route(evidence, asks, dict(verifier=mode, thresholds={})),
        verified=evidence["verifiers"][mode] == "pass",
    )


def evaluate(job):
    root, label, key, sha, receipt = job
    folder = root / "fits" / label
    path = folder / (key + ".json")
    predpath = root / "predictions" / label / (key + ".json")
    pred = common.read_unique(predpath)
    identity = dict(
        sha=sha,
        weights=receipt["weights"],
        study=receipt["study"],
        prediction=common.digest(predpath),
        selection=receipt["selection"],
    )
    require(
        pred["sha"] == sha
        and pred["weights"] == identity["weights"]
        and pred["predictor"] == receipt["predictor"]
        and pred["selection"] == receipt["selection"],
        "prediction is not bound to this experiment",
    )
    if path.exists():
        saved = common.read_unique(path)
        require(all(saved[k] == v for k, v in identity.items()), "changed fit receipt")
        return
    meta, obs, target = detail_panel.read(root, key, sha)
    truth, raw = meta["truth"], pred["raw"]
    split, policy = receipt["split"], receipt["policy"]
    all_edits = split == "dev"
    edits = [] if all_edits else policy["edits"]
    inspector = scan_screen.measure
    if split in aperture_predict.CONFIRM:
        modes = tuple(dict.fromkeys(("fixed", policy["verifier"])))
        inspector = partial(inspector, modes=modes)
    started = time.monotonic()
    final_code, info = opening_choice.refine(
        raw, obs, edits=edits, development=all_edits, inspect_draft=inspector
    )
    elapsed = time.monotonic() - started
    options = info.get("replay", {})
    fallback = empty_option(info)
    unique = {}
    for option in options.values() if options else [fallback]:
        code = option["code"]
        token = repr(code)
        if token not in unique:
            need_geometry = "pass" in option["inspection"]["verifiers"].values()
            try:
                unique[token] = deadline.bounded(150, grade, truth, code, target, need_geometry)
            except (TimeoutError, RuntimeError) as exc:
                unique[token] = dict(
                    executable=0,
                    exact=0,
                    complete=0,
                    geometry_v3=0 if need_geometry else None,
                    failure=type(exc).__name__,
                )
        option.update(
            grade=unique[token], exact=unique[token]["exact"], complete=unique[token]["complete"]
        )
    comparisons = info.get("small", [])
    row = dict(
        **identity,
        small_trials=dict(
            attempted=len(comparisons),
            complete=sum(
                len(t.get("pairs", [])) == len(t["tested"]) * (len(t["tested"]) - 1) // 2
                for t in comparisons
            ),
            winner=sum(bool(t.get("winner")) for t in comparisons),
        ),
        panel=meta["panel"],
        group=meta["group"],
        origin="learned",
        noise_mm=meta["noise_mm"],
        dropout=meta["dropout"],
        raw=pred["raw_score"],
        small_seconds=info.get("small_seconds", 0.0),
        small_seconds_unknown=elapsed
        if info.get("failure") in ("RuntimeError", "TimeoutError")
        else 0.0,
        fit_elapsed=elapsed,
        failure=info.get("failure"),
    )
    if split == "dev":
        try:
            row["fields"] = deadline.bounded(
                90,
                opening_evidence.numeric_diagnosis,
                truth,
                raw,
                info,
                obs,
                [61, panel.START["dev"] + int(key.rsplit("-", 1)[1])],
            )
        except (RuntimeError, TimeoutError) as exc:
            row.update(fields=[], diagnostic_failure=type(exc).__name__)
    if split in ("dev", "devscope"):
        row["fit"] = info
        if not options:
            row["failed_option"] = fallback
    else:
        cont = options.get("continuous", fallback)
        final = options.get(gated_search.key(edits), fallback)
        row["continuous"], row["final"] = [routed(option, policy) for option in (cont, final)]
        row["openings"] = resolution.opening_scores(
            truth,
            pred["decoded_first"],
            final_code if final["grade"]["executable"] else None,
            float(obs["pitch_mm"]),
            pred["proposals"],
        )
        row["small_flips"] = opening_evidence.small_flip_changes(
            truth, info, edits, float(obs["pitch_mm"])
        )
        row["type_changes"] = opening_evidence.type_changes(
            truth, cont["code"], final_code, float(obs["pitch_mm"])
        )
    common.freeze(path, row)


def fit(root, label, split, workers):
    require(split in ("dev", "devscope", "test", "shift"), "rescans require raw predictions only")
    pred_dir = root / "predictions" / label
    pred_receipt = common.read_unique(pred_dir / (split + ".receipt"))
    inputs, proof = aperture_predict.authorize(root, split, label, pred_receipt["device"])
    require(
        pred_receipt == dict(**proof, label=label, split=split, panel=detail_panel.binding(inputs)),
        "changed prediction receipt",
    )
    folder = root / "fits" / label
    common.folder(folder)
    policy = {}
    study = source()
    if split in aperture_predict.CONFIRM:
        lock = common.read_unique(root / "selection.json")
        require(lock["study"] == study, "confirmation scoring source changed")
        policy = lock["policies"][label]
    elif split == "devscope":
        prior = common.read_unique(root / "gates" / (label + ".edits"))
        require(
            prior["weights"] == proof["weights"] and prior["study"] == study,
            "changed development edits",
        )
        policy = prior["edit"]
    receipt = dict(
        **proof, split=split, study=study, policy=policy, panel=detail_panel.binding(inputs)
    )
    common.freeze(folder / (split + ".receipt"), receipt)
    require(workers > 0, "positive worker count required")
    with (folder / (split + ".lock")).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = []
        for k, v in inputs.items():
            job = (root, label, k, v, receipt)
            if (folder / (k + ".json")).exists():
                evaluate(job)
            else:
                work.append(job)
        with ProcessPoolExecutor(workers, initializer=common.warm) as pool:
            # Release the whole batch to cool together, outside the native deadlines.
            batch = workers * 2
            for i in range(0, len(work), batch):
                common.cool()
                list(pool.map(evaluate, work[i : i + batch]))
                if i // batch % 10 == 0:
                    print(split, min(i + batch, len(work)), len(work), flush=True)


def rows_for(root, label, split):
    inputs = common.read_unique(root / (split + ".json"))
    require(
        set(inputs) == {detail_panel.key(p, i) for p, i in panel.plan(split)}, "incomplete inputs"
    )
    folder = root / "fits" / label
    receipt = common.read_unique(folder / (split + ".receipt"))
    require(
        receipt["study"] == source()
        and receipt["panel"] == detail_panel.binding(inputs)
        and receipt["weights"] == common.digest(root / "models" / (label + ".pt")),
        "changed fit source",
    )
    for key, sha in inputs.items():
        row = common.read_unique(folder / (key + ".json"))
        require(
            row["sha"] == sha
            and row["weights"] == receipt["weights"]
            and row["study"] == receipt["study"]
            and row["prediction"] == common.digest(root / "predictions" / label / (key + ".json")),
            "changed fit row",
        )
        yield row


def select(root, label, *, screens):
    common.folder(root / "gates")
    ordinary = list(rows_for(root, label, "dev"))
    edit = opening_evidence.select_edits(ordinary)
    prior = dict(weights=ordinary[0]["weights"], study=ordinary[0]["study"], edit=edit)
    common.freeze(root / "gates" / (label + ".edits"), prior)
    if screens:

        def evidence(row):
            opt = (
                row["fit"]["replay"][gated_search.key(edit["edits"])]
                if "replay" in row["fit"]
                else row["failed_option"]
            )
            return dict(
                panel=row["panel"],
                group=row["group"],
                origin=row["origin"],
                noise_mm=row["noise_mm"],
                dropout=row["dropout"],
                complete=opt["complete"],
                geometry_v3=opt["grade"]["geometry_v3"],
                screen=opt["inspection"],
                questions=bool(opening_choice.questions(opt, edit["questions"])),
            )

        scope_rows = list(rows_for(root, label, "devscope"))
        screen = calibrate_screen.select(map(evidence, ordinary), map(evidence, scope_rows))
        common.freeze(
            root / "gates" / (label + ".json"),
            dict(
                **prior,
                screen=screen,
                fields=opening_evidence.paired_fields(r["fields"] for r in ordinary),
                diagnostic_failures=sum(bool(r.get("diagnostic_failure")) for r in ordinary),
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("dev", "devscope", "test", "shift", "edits", "gates"))
    parser.add_argument("label")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    require(bool(aperture_predict.MODEL.fullmatch(args.label)), "unexpected model")
    os.umask(0o077)
    if args.action in ("edits", "gates"):
        select(args.root, args.label, screens=args.action == "gates")
    else:
        fit(args.root, args.label, args.action, args.workers)


if __name__ == "__main__":
    main()
