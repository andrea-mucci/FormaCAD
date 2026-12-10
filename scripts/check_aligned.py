"""Private Gen-59 inference and scoring. Authorize on the local host before dispatch.

Only send the aggregate receipt digest, scalar settings and source to a temporary
worker. Regenerate its panel independently. Never replace a lost confirmation
reservation. Replay fits from saved predictions without repeating inference.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re

from formacad.eval import aligned_study as study, detail_study, geometry_v3
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from formacad.models import detail
from formacad.solvers import local_search
from scripts import (
    aligned_panel as panel,
    check_detail as legacy,
    check_readability as common,
    detail_panel as old,
)


def captures(root, split):
    return {
        key: common.digest(root / "panel" / (key + ".npz"))
        for p, i in panel.plan(split)
        for key in [old.key(p, i)]
    }


def sources():
    base = Path(__file__).resolve().parents[1]
    files = [
        *base.joinpath("formacad").rglob("*.py"),
        *(
            base / "scripts" / f"{s}.py"
            for s in (
                "check_aligned",
                "aligned_panel",
                "check_detail",
                "detail_panel",
                "check_readability",
            )
        ),
    ]
    return old.binding({str(f.relative_to(base)): common.digest(f) for f in files})


def receipt(root, label, split, policy, seal):
    require(
        re.fullmatch(r"(P2|P3|P2\+DN|AR)-(96000|192000)-(600000|2400000|4800000)-590[0-3]", label),
        "invalid model",
    )
    arm, n, total, seed = label.split("-")
    report = common.read_unique(root / "models" / (label + ".json"))
    require(
        (arm, int(n), int(total), int(seed))
        == (report["arm"], report["programs"], report["examples"], report["seed"]),
        "wrong checkpoint",
    )
    require(
        5000000 <= report["parameters"] <= 8000000
        and report["peak_reserved_bytes"] < 6000000000
        and report["ledger"] <= 43200
        and report["steps"] * report["batch_size"] == int(total),
        "invalid run",
    )
    return dict(
        label=label,
        split=split,
        policy=policy,
        panel=old.binding(seal),
        training=report["sha256"],
        source=sources(),
        weights=common.digest(root / "models" / (label + ".pt")),
    )


def authorize(root, record, seal):
    label, split = record["label"], record["split"]
    arm, n, total, seed = label.split("-")
    require(common.read_unique(root / (split + ".json")) == seal, "changed local panel")
    require(legacy.train_digest(root, int(n)) == record["training"], "wrong training inputs")
    from scripts.calibrate_geometry import verified
    from scripts.supplement_controls import verified as checked_oracle

    controls = verified(root / "controls")
    require(controls["n"] == 500, "finish calibration first")
    policy = record["policy"]
    require(set(policy) <= {"rims", "add", "m1", "m2"}, "unexpected search settings")
    if policy.get("rims"):
        require(
            checked_oracle(root, "rim")["fully_evaluated"] == 500,
            "run rim oracle",
        )
    if policy.get("add"):
        oracle = checked_oracle(root, "add")
        require(
            oracle["fully_evaluated"] == 500
            and oracle["enable"]
            and oracle.get("restored", 0) > 5 * oracle.get("spurious", 0),
            "addition gate failed",
        )
    if int(seed) != 5900:
        audit = common.read_unique(root / "split.json")
        require(
            audit[split] == record["panel"] and audit[str(n)] == record["training"],
            "split not verified",
        )
        selection = common.read_unique(root / "selection.json")
        require(
            int(seed) in study.SEEDS
            and (arm, int(n), int(total))
            == (selection["arm"], selection["count"], selection["presentations"]),
            "unselected confirmation",
        )
        require(record["policy"] == selection["policy"], "changed policy")
    else:
        require(split == "dev", "confirmation unavailable during development")
    directory = root / "reservations"
    common.folder(directory)
    name = f"{seed}-{split}" if split != "dev" else label + "-" + old.binding(record["policy"])
    with (directory / (name + ".json")).open("x") as stream:
        json.dump(record, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    return old.binding(record)


def init(checkpoint):
    legacy.init(checkpoint)


def infer(obs):
    return detail.predict_passes(legacy.model, obs)


def once(path, sha, obs):
    saved = path.with_suffix(".draft")
    marker = path.with_suffix(".claim")
    if saved.exists():
        record = common.read_unique(saved)
        require(record["sha"] == sha == marker.read_text(), "changed prediction")
        return record
    if marker.exists():
        require(marker.read_text() == sha, "changed claim")
        record = dict(sha=sha, failure="interrupted")
    else:
        with marker.open("x") as stream:
            stream.write(sha)
            stream.flush()
            os.fsync(stream.fileno())
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            record = dict(sha=sha, passes=deadline.bounded(90, infer, obs))
        except (RuntimeError, TimeoutError) as exc:
            record = dict(sha=sha, failure=type(exc).__name__)
    common.freeze(saved, record)
    return record


def evaluate(job):
    root, folder, key, sha, passes, policy, mode = job
    path = folder / (key + ".json")
    if path.exists():
        row = common.read_unique(path)
        require(row["sha"] == sha, "changed input")
        return row
    common.cool()
    meta, obs, target = old.read(root, key, sha)
    truth = meta["truth"]
    draft = once(folder.parent / key, sha, obs)
    codes = draft.get("passes", [None] * passes)
    require(len(codes) == passes, "missing pass")
    cache = {}

    def grade(code):
        token = repr(code)
        if token not in cache:
            try:
                if mode == "screen":
                    result = deadline.bounded(90, legacy.structure, truth, code) if code else {}
                else:
                    result = (
                        deadline.bounded(150, geometry_v3.grade, truth, code, target)
                        if code
                        else {}
                    )
            except (RuntimeError, TimeoutError) as exc:
                result = dict(failure=type(exc).__name__)
            result["features"] = detail_study.features(
                truth, code if result.get("executable") else None, float(obs["pitch_mm"])
            )
            cache[token] = result
        return dict(cache[token])

    row = dict(**meta, sha=sha, draft=draft)
    for i, code in enumerate(codes, 1):
        row[f"pass{i}"] = grade(code)
    row["raw"] = grade(codes[-1])
    if mode == "fit":
        raw = codes[-1]
        try:
            final, info = local_search.refine(raw, obs, **policy) if raw else (None, {})
        except Exception as exc:
            final, info = raw, dict(failure=type(exc).__name__, continuous=raw)
        row.update(fit=info, code=final)
        for stage, code, verified, summary, questions in [
            (
                "continuous",
                info.get("continuous"),
                info.get("continuous_accepted"),
                info.get("continuous_score", {}),
                [
                    q
                    for q in info.get("unresolved", [])
                    if isinstance(q, dict) and q.get("kind") == "invalid cut removed"
                ],
            ),
            (
                "final",
                final,
                info.get("accepted"),
                info.get("final", {}),
                info.get("unresolved", []),
            ),
        ]:
            score = grade(code)
            threshold = (summary or {}).get("worst")
            passed = verified and score.get("executable") and threshold is not None
            row[stage] = dict(
                score,
                decision=study.decision(passed, questions),
                threshold=threshold,
                unresolved=questions,
            )
    common.freeze(path, row)
    return row


def run(root, label, split, policy, mode, workers, action, token):
    seal = captures(root, split)
    record = receipt(root, label, split, policy, seal)
    if action == "reserve":
        return authorize(root, record, seal)
    require(token == old.binding(record), "missing or mismatched local receipt")
    base = root / "scores" / label
    common.folder(base)
    folder = base / (mode + "-" + old.binding(policy))
    common.folder(folder)
    passes = {"P2": 2, "P3": 3, "P2+DN": 2, "AR": 1}[label.split("-")[0]]
    with (base / (split + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        common.freeze(
            base / (split + ".binding"), {k: v for k, v in record.items() if k != "policy"}
        )
        if action == "score":
            jobs = ((root, folder, key, sha, passes, policy, mode) for key, sha in seal.items())
            rows = list(
                common.pooled(evaluate, jobs, workers, init, (root / "models" / (label + ".pt"),))
            )
        else:
            rows = []
            for key, sha in seal.items():
                row = common.read_unique(folder / (key + ".json"))
                require(
                    row["sha"] == sha == (base / (key + ".claim")).read_text()
                    and row["draft"] == common.read_unique(base / (key + ".draft")),
                    "changed result",
                )
                rows.append(row)
        require(len(rows) == len(seal), "missing attempts")
        stages = ["raw", *(f"pass{i + 1}" for i in range(passes))]
        if mode == "fit":
            stages += ["continuous", "final"]
            curves = {
                p: {
                    stage: list(study.curve([r for r in rows if r["panel"] == p], stage))
                    for stage in ("continuous", "final")
                }
                for p in panel.GROUPS[split]
            }
            common.freeze(folder / (split + ".curves"), curves)
        summary = {stage: study.aggregate(rows, stage) for stage in stages}
        common.freeze(folder / (split + ".summary"), summary)
        return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["reserve", "score", "verify"])
    parser.add_argument("label")
    parser.add_argument("split", choices=panel.GROUPS)
    parser.add_argument("--policy", type=json.loads, default={})
    parser.add_argument("--mode", choices=["screen", "grade", "fit"], default="screen")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--token")
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))
