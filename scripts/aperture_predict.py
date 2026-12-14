"""One private inference attempt per learned checkpoint and Gen-61 scan."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import inspect
from fractions import Fraction
import multiprocessing
import os
from pathlib import Path
import re

from formacad.data.private_io import disable_crash_dumps
from formacad.eval import resolution, scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from formacad.models import checkpoint as checkpoint_io, detail, program as network
from formacad.solvers import local_search, precision
from scripts import aperture_panel as panel, check_readability as common, detail_panel

BASE = tuple(f"defect-P2-192000-2400000-{s}" for s in (6001, 6002, 6003))
T1 = "defect-T1-192000-2400000-6100"
MODEL = re.compile(
    r"(?:continued-)?defect-(?:P2-192000-2400000-600[1-3]|T1-192000-2400000-610[0-2])"
)
CONFIRM = frozenset(("test", "train", "shift"))


def source():
    root = Path(__file__).resolve().parents[1]
    names = (
        "models/aligned",
        "models/program",
        "models/detail",
        "models/checkpoint",
        "data/readable",
        "data/camera",
        "kernel/program",
        "kernel/axial_program",
        "kernel/deadline",
        "eval/resolution",
        "eval/scan_frame",
        "eval/programs",
    )
    paths = [root / "formacad" / (name + ".py") for name in names]
    paths.extend([Path(__file__), Path(detail_panel.__file__)])
    hashes = {str(p.relative_to(root)): common.digest(p) for p in paths}
    for fn in (precision.decode, precision._decode, precision._face, local_search.clamp):
        hashes[fn.__module__ + "." + fn.__name__] = hashlib.sha256(
            inspect.getsource(fn).encode()
        ).hexdigest()
    return detail_panel.binding(hashes)


def authorize(root, split, label, device, *, protocol=panel):
    require(MODEL.fullmatch(label) and split in protocol.GROUPS, "invalid split or checkpoint")
    checkpoint = root / "models" / (label + ".pt")
    weights = common.digest(checkpoint)
    predictor = source()
    rows = common.read_unique(root / (split + ".json"))
    require(
        set(rows) == {detail_panel.key(p, i) for p, i in protocol.plan(split)}, "incomplete panel"
    )
    if protocol is not panel:
        predictor = detail_panel.binding(
            dict(raw=predictor, panels=common.digest(Path(protocol.__file__)))
        )
    selection = None
    if split in CONFIRM:
        path = root / "selection.json"
        selection = common.digest(path)
        lock = common.read_unique(path)
        require(
            lock["models"].get(label) == weights
            and label in lock["policies"]
            and lock["panels"].get(split) == detail_panel.binding(rows)
            and lock["predictor"] == predictor,
            "confirmation lock mismatch",
        )
        if protocol is not panel:
            require(split in lock["allowed"][label], "split outside confirmation plan")
            if label in lock["ordinary_only"]:
                rows = {k: v for k, v in rows.items() if k.startswith("test-")}
    return rows, dict(weights=weights, predictor=predictor, device=device, selection=selection)


def synced_claim(path, binding):
    with path.open("x") as stream:
        stream.write(binding)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def infer_once(folder, key, proof, model, obs):
    claim, draft = folder / (key + ".claim"), folder / (key + ".draft")
    binding = detail_panel.binding(proof)
    if claim.exists():
        require(claim.read_text() == binding, "changed prediction claim")
        if draft.exists():
            result = common.read_unique(draft)
            require(result["binding"] == binding, "changed stored inference")
            return result
        result = dict(binding=binding, passes=[], proposals=None, failure="interrupted")
    else:
        require(not draft.exists(), "orphan prediction")
        synced_claim(claim, binding)
        try:
            passes, proposals = detail.predict_with_proposals(model, obs)
            result = dict(binding=binding, passes=passes, proposals=proposals)
        except (ValueError, RuntimeError, OverflowError) as exc:
            result = dict(binding=binding, passes=[], proposals=None, failure=type(exc).__name__)
    common.freeze(draft, result)
    # A claim is durable before inference. Flush the result before queuing CAD work.
    with draft.open("rb") as stream:
        os.fsync(stream.fileno())
    fd = os.open(folder, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return result


def grade_raw(truth, code):
    if not code:
        return dict(executable=0, exact=0)
    try:
        program.build(code)
    except Exception as exc:
        return dict(executable=0, exact=0, failure=type(exc).__name__)
    try:
        exact = truth is not None and scan_frame.errors(truth, code) is not None
    except Exception as exc:
        return dict(executable=1, exact=0, failure=type(exc).__name__)
    return dict(executable=1, exact=int(exact))


def finish(path, meta, pitch, proof, result):
    passes = result["passes"]
    decoded, errors = [], []
    for code in passes:
        try:
            decoded.append(precision.decode(code))
            errors.append(None)
        except Exception as exc:
            decoded.append(None)
            errors.append(type(exc).__name__)
    raw, first = (decoded[-1], decoded[0]) if decoded else (None, None)
    try:
        raw_score = deadline.bounded(90, grade_raw, meta["truth"], raw)
    except (TimeoutError, RuntimeError) as exc:
        raw_score = dict(executable=0, exact=0, failure=type(exc).__name__)
    counts = resolution.opening_scores(meta["truth"], first, raw, pitch, result["proposals"])
    common.freeze(
        path,
        dict(
            **proof,
            panel=meta["panel"],
            passes=passes,
            proposals=result["proposals"],
            failure=result.get("failure"),
            raw=raw,
            decoded_first=first,
            decode_errors=errors,
            raw_score=raw_score,
            openings=counts,
        ),
    )


def summarize(rows):
    counts, bins, smallest = Counter(), defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        counts.update(
            n=1,
            executable=row["raw_score"]["executable"],
            exact=row["raw_score"]["exact"],
            inference_failures=int(bool(row["failure"])),
        )
        openings = row["openings"]
        if openings:
            for size, values in openings["bins"].items():
                bins[size].update(values)
            smallest[openings["smallest"]].update(n=1, exact=row["raw_score"]["exact"])
    return dict(
        counts=dict(counts),
        bins={k: dict(v) for k, v in bins.items()},
        smallest={k: dict(v) for k, v in smallest.items()},
    )


def full_rows(folder, rows, proof):
    for key, sha in rows.items():
        row = common.read_unique(folder / (key + ".json"))
        require(
            row["sha"] == sha and all(row[k] == v for k, v in proof.items()), "changed prediction"
        )
        draft = common.read_unique(folder / (key + ".draft"))
        binding = detail_panel.binding(dict(**proof, sha=sha))
        require(
            (folder / (key + ".claim")).read_text() == binding == draft["binding"]
            and all(row[name] == draft.get(name) for name in ("passes", "proposals", "failure")),
            "prediction differs from single-use claim or stored forward",
        )
        yield row


def load_model(checkpoint, label, device, *, training_digest=None):
    import torch

    record = torch.load(checkpoint, weights_only=True, map_location="cpu")
    report = record["summary"]
    official = common.read_unique(checkpoint.with_suffix(".json"))
    name = f"defect-{report['arm']}-{report['programs']}-{report['examples']}-{report['seed']}"
    if report.get("parent_sha256"):
        name = "continued-" + name
    require(
        report == official
        and label == name
        and not report["timing"]
        and report["defects"]
        and report["batch_size"] * report["steps"] == report["examples"] == 2_400_000
        and report["programs"] == 192_000
        and (training_digest is None or report["sha256"] == training_digest)
        and 5_000_000 <= report["parameters"] <= 8_000_000
        and report["peak_reserved_bytes"] < 6_000_000_000,
        "wrong or incomplete checkpoint",
    )
    model, _ = checkpoint_io.restore_record(
        record,
        lambda: detail.create(report["arm"]),
        arm=report["arm"],
        version=detail.VERSION,
        operations=list(network.OPS),
    )
    return model.to(device).eval()


def predict(root, split, label, device, workers, yield_on=None, *, protocol=panel):
    import torch

    require(workers > 0, "positive grading worker count required")
    require(yield_on is None or split == "devscope", "only development scope may be preempted")
    os.umask(0o077)
    disable_crash_dumps()
    torch.set_num_threads(1)
    rows, proof = authorize(root, split, label, device, protocol=protocol)
    folder = root / "predictions" / label
    common.folder(folder)
    checkpoint = root / "models" / (label + ".pt")
    with (folder / (split + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from scripts import check_detail

        model = load_model(
            checkpoint, label, device, training_digest=check_detail.train_digest(root, 192000)
        )
        require(common.digest(checkpoint) == proof["weights"], "changed checkpoint")
        receipt = dict(**proof, label=label, split=split, panel=detail_panel.binding(rows))
        common.freeze(folder / (split + ".receipt"), receipt)
        pending = deque()
        preempted = False
        # Spawn CPU-only graders. Only these workers fork for bounded OCCT work.
        # The inference process can keep its CUDA context across all scans.
        with ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=disable_crash_dumps,
        ) as pool:
            for key, sha in rows.items():
                path = folder / (key + ".json")
                if path.exists():
                    continue
                if yield_on is not None and yield_on.exists():
                    preempted = True
                    break
                common.cool()
                meta, obs, _ = detail_panel.read(root, key, sha)
                require(key.startswith(meta["panel"] + "-"), "changed panel metadata")
                per_case = dict(**proof, sha=sha)
                pred = infer_once(folder, key, per_case, model, obs)
                pending.append(
                    pool.submit(finish, path, meta, float(obs["pitch_mm"]), per_case, pred)
                )
                if len(pending) >= 3 * workers:
                    pending.popleft().result()
            while pending:
                pending.popleft().result()
        if preempted:
            # No open claim, and the scoring queue has drained. Reuse all completed
            # observations when this lower-priority development job resumes.
            return None
        summary = summarize(full_rows(folder, rows, proof))
        common.freeze(folder / (split + ".summary"), summary)
        return summary


def development(root, label):
    folder = root / "predictions" / label
    receipt = common.read_unique(folder / "dev.receipt")
    rows, proof = authorize(root, "dev", label, receipt["device"])
    require(
        receipt == dict(**proof, label=label, split="dev", panel=detail_panel.binding(rows)),
        "changed development receipt",
    )
    recomputed = summarize(full_rows(folder, rows, proof))
    require(recomputed == common.read_unique(folder / "dev.summary"), "changed development data")
    return recomputed


def rules(base, trial, longer=None):
    """Use exact fractions: compare percentage-point gains to all three stored seeds."""
    require(len(base) == 3, "three baseline seeds required")

    def rates(summary):
        row = summary["counts"]
        require(row["n"] == 1000 and 0 <= row["exact"] <= row["n"], "wrong development denominator")
        small = Counter()
        for size in ("4-6", "6-8"):
            small.update(summary["bins"].get(size, {}))
        require(
            0 < small["n"] and 0 <= small["first_found"] <= small["n"], "missing small openings"
        )
        return (
            Fraction(row["exact"], row["n"]),
            Fraction(small["first_found"], small["n"]),
            small["n"],
        )

    parts = [rates(row) for row in base]
    raw, found, n = rates(trial)
    require(all(v[2] == n for v in parts), "different development opening denominators")
    gain = raw - sum(v[0] for v in parts) / 3
    lift = found - sum(v[1] for v in parts) / 3
    extra = None if longer is None else rates(longer)[0] - parts[0][0]
    return dict(
        rule8=gain >= Fraction(2, 100) and lift >= Fraction(5, 100),
        exact_gain_pp=float(100 * gain),
        first_found_gain_pp=float(100 * lift),
        rule9=None if extra is None else extra >= Fraction(2, 100),
        longer_exact_gain_pp=None if extra is None else float(100 * extra),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=(*panel.GROUPS, "choose"))
    parser.add_argument("label", nargs="?")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--yield-on",
        type=Path,
        help="finish in-flight devscope cases and pause when this file appears",
    )
    parser.add_argument(
        "--longer", action="store_true", help="include completed T2 development run"
    )
    args = parser.parse_args()
    if args.split == "choose":
        require(not args.label, "unexpected model label")
        result = rules(
            [development(args.root, b) for b in BASE],
            development(args.root, T1),
            development(args.root, "continued-" + BASE[0]) if args.longer else None,
        )
        common.freeze(args.root / "training-decision.json", result)
        print(result)
    else:
        require(bool(args.label) and not args.longer, "provide model label")
        result = predict(
            args.root, args.split, args.label, args.device, args.workers, args.yield_on
        )
        print(result["counts"] if result else "development scope paused between cases", flush=True)


if __name__ == "__main__":
    main()
