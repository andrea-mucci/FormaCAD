"""One-shot private evaluation. Selection and authoritative seals live on the local host."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path

import torch

from formacad.eval import detail_study as study, scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from formacad.models import detail
from formacad.solvers import type_search
from scripts import check_readability as common, check_scan_frame, detail_panel as panel


def name(arm, count, presentations, seed):
    return f"{arm}-{count}-{presentations}-{seed}"


def gate(root):
    sanity = common.read_unique(root / "score/sanity/summary.json")
    require(
        sanity["passed"]
        and sanity["n"] == 500
        and sanity["scorer"] == check_scan_frame.fingerprint(),
        "run all score controls first",
    )
    return sanity["scorer"]


def captures(root, split, expected=None):
    rows = {
        panel.key(p, i): common.digest(root / "panel" / (panel.key(p, i) + ".npz"))
        for p, i in panel.plan(split)
    }
    if expected is None:
        require(common.read_unique(root / (split + ".json")) == rows, "changed panel")
    else:
        require(panel.binding(rows) == expected, "regenerated panel differs")
    return rows


def train_digest(root, count):
    rows = common.read_unique(root / "train" / f"manifest-{count}.json")
    require([r["start"] for r in rows] == list(range(0, count, 64)), "missing training rows")
    return hashlib.sha256(b"".join(bytes.fromhex(r["sha256"]) for r in rows)).hexdigest()


def init(checkpoint):
    global model
    common.initialize(None, None)
    torch.set_num_threads(1)
    model = detail.load(checkpoint).eval()


def infer(obs):
    return detail.predict(model, obs)


def once(path, sha, obs):
    saved = path.with_suffix(".draft")
    marker = path.with_suffix(".claim")
    if saved.exists():
        record = common.read_unique(saved)
        require(record["sha"] == sha and marker.read_text() == sha, "changed attempt")
        return record
    if marker.exists():
        require(marker.read_text() == sha, "changed claim")
        record = dict(sha=sha, code=None, failure="interrupted")
    else:
        with marker.open("x") as stream:
            stream.write(sha)
            stream.flush()
            os.fsync(stream.fileno())
        fd = os.open(marker.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            record = dict(sha=sha, code=deadline.bounded(90, infer, obs))
        except (RuntimeError, TimeoutError) as exc:
            record = dict(sha=sha, code=None, failure=type(exc).__name__)
    common.freeze(saved, record)
    return record


def structure(truth, code):
    program.build(code)
    return dict(executable=1, exact=int(scan_frame.errors(truth, code) is not None))


def evaluate(job):
    root, output, key, sha, fit, merged = job
    path = output / (key + ".json")
    previous = common.read_unique(path) if path.exists() else None
    if previous:
        require(previous["sha"] == sha, "changed result input")
        if not fit or ("final" in previous and (not merged or "merged" in previous)):
            return previous
    common.cool()
    meta, obs, target = panel.read(root, key, sha)
    truth = meta.pop("truth")
    draft = once(path, sha, obs)
    raw = draft["code"]
    cache = {}

    def grade(code, returned=False):
        token = repr(code)
        if token not in cache:
            try:
                score = (
                    {}
                    if code is None
                    else (
                        deadline.bounded(120, scan_frame.grade, truth, code, target)
                        if fit
                        else deadline.bounded(90, structure, truth, code)
                    )
                )
            except (RuntimeError, TimeoutError) as exc:
                score = dict(failure=type(exc).__name__)
            score["features"] = study.features(
                truth, code if score.get("executable") else None, float(obs["pitch_mm"])
            )
            cache[token] = score
        return dict(cache[token], returned=int(returned))

    row = dict(**meta, sha=sha, draft=draft, raw=grade(raw))
    if fit:

        def search(merge):
            if raw is not None:
                try:
                    return type_search.refine(raw, obs, merged=merge)
                except Exception as exc:
                    return raw, dict(
                        failure=type(exc).__name__,
                        accepted=False,
                        continuous=raw,
                        continuous_accepted=False,
                    )
            return None, dict(accepted=False, continuous=None, continuous_accepted=False)

        final, info = search(False)
        row.update(
            fit=info,
            code=final,
            continuous=grade(info["continuous"], info["continuous_accepted"]),
            final=grade(final, info["accepted"]),
        )
        if merged:
            same = raw is None or type_search.merged_start(raw) == raw
            other, extra = (final, info) if same else search(True)
            row.update(merged_fit=extra, merged_code=other, merged=grade(other, extra["accepted"]))
    if previous:
        require(
            previous["draft"] == draft
            and previous["raw"].get("exact", 0) == row["raw"].get("exact", 0),
            "development decision changed",
        )
    common.write(path, row)
    return row


def results(root, label, split):
    for p, i in panel.plan(split):
        row = common.read_unique(root / "scores" / label / (panel.key(p, i) + ".json"))
        require(row["panel"] == p, "wrong panel")
        yield row


def choose(root, extended):
    gate(root)
    seal = captures(root, "dev")

    def stats(arm, n):
        label = name(arm, 96000, n, 5800)
        rows = list(results(root, label, "dev"))
        require([r["sha"] for r in rows] == list(seal.values()), "unverified development inputs")
        receipt = common.read_unique(root / "scores" / label / "dev.receipt")
        require(
            receipt
            == evidence(root, label, "dev", panel.binding(seal), train_digest(root, 96000), None),
            "unverified development model",
        )
        return study.summarize(rows)

    short = {a: stats(a, 600000) for a in study.ARMS}
    arm = study.winner(short)
    common.freeze(root / "winner.json", dict(arm=arm, short=short))
    if not extended:
        print(arm)
        return
    long = stats(arm, 2400000)
    choice = study.select(short, long, arm)
    common.freeze(
        root / "selection.json",
        dict(choice=choice, long=long, winner=common.digest(root / "winner.json")),
    )
    print(choice, common.digest(root / "selection.json"))


def evaluator_digest():
    root = Path(__file__).resolve().parents[1]
    files = (
        "scripts/check_detail.py",
        "scripts/detail_panel.py",
        "scripts/check_readability.py",
        "scripts/check_compositions.py",
        "formacad/eval/detail_study.py",
        "formacad/eval/scan_frame.py",
        "formacad/eval/programs.py",
        "formacad/data/camera.py",
        "formacad/data/readable.py",
        "formacad/data/programs.py",
        "formacad/models/program.py",
        "formacad/models/detail.py",
        "formacad/models/checkpoint.py",
        "formacad/kernel/program.py",
        "formacad/kernel/deadline.py",
        "formacad/solvers/type_search.py",
        "formacad/solvers/program_fit.py",
        "formacad/solvers/surface_fit.py",
        "formacad/solvers/tool_rays.py",
    )
    return panel.binding({k: common.digest(root / k) for k in files})


def evidence(root, label, split, seal, training, selection):
    checkpoint = root / "models" / (label + ".pt")
    summary = torch.load(checkpoint, map_location="cpu", weights_only=True)["summary"]
    require(
        name(summary["arm"], summary["programs"], summary["examples"], summary["seed"]) == label
        and summary["steps"] * summary["batch_size"] == summary["examples"]
        and summary["sha256"] == training,
        "checkpoint does not match release",
    )
    return dict(
        label=label,
        split=split,
        panel=seal,
        training=training,
        weights=common.digest(checkpoint),
        selection=selection,
        scorer=gate(root),
        evaluator=evaluator_digest(),
    )


def run(args):
    root, label, split = args.root, args.label, args.split
    arm, count, n, seed = label.split("-")
    count, n, seed = map(int, (count, n, seed))
    selection = None
    merge = False
    if seed in study.SEEDS or args.fit:
        selected = common.read_unique(root / "selection.json")
        choice = selected["choice"]
        require(
            arm == choice["arm"] and n == choice["presentations"], "wrong selected configuration"
        )
        merge = choice["merged"]
        if seed in study.SEEDS:
            require(count == choice["count"], "wrong final size")
            selection = common.digest(root / "selection.json")
    require(
        seed in study.SEEDS or (seed == 5800 and split == "dev" and count == 96000), "invalid split"
    )
    require(
        split != "test" or (seed in study.SEEDS and args.fit), "confirmation requires locked fit"
    )
    rows = captures(root, split, args.panel_digest)
    training = args.training_digest or train_digest(root, count)
    receipt = evidence(root, label, split, panel.binding(rows), training, selection)
    if split == "test":
        reservation = args.reservation
        if reservation is None:
            local = common.read_unique(root / "reservations" / f"{seed}.json")
            reservation = panel.binding(local)
        require(reservation == panel.binding(receipt), "missing or changed local reservation")
    output = root / "scores" / label
    common.folder(output)
    with (output / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        common.freeze(output / (split + ".receipt"), receipt)
        jobs = (
            (root, output, k, v, args.fit and not k.startswith("train-"), merge)
            for k, v in rows.items()
        )
        for _ in common.pooled(
            evaluate, jobs, args.workers, init, (root / "models" / (label + ".pt"),)
        ):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("dev", "test", "winner", "select"))
    parser.add_argument("--label")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--reservation", help="local single-use receipt digest for temporary host")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--panel-digest", help="temporary host only, verified local aggregate")
    parser.add_argument("--training-digest", help="temporary host only, verified local aggregate")
    args = parser.parse_args()
    os.umask(0o077)
    common.folder(args.root)
    if args.split in ("winner", "select"):
        choose(args.root, args.split == "select")
    else:
        run(args)


if __name__ == "__main__":
    main()
