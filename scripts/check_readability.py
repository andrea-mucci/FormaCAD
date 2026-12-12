"""Generate sealed panels, select on development only and score three locked final seeds.

CPU only. Set OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1 before startup.
All artifacts, including seals and individual predictions, belong outside the checkout.
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import cadquery as cq
import numpy as np

from formacad.data import camera, programs, readable
from formacad.data.private_io import disable_crash_dumps, read_unique
from formacad.eval import programs as study, readability as metrics
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from formacad.solvers import program_fit, stock_family
from scripts.check_compositions import AUDIT, challenge, describe, digest, folder, write

A6 = (
    "L-bracket",
    "hex-pocket",
    "D-hole",
    "ring-groove",
    "edge-notch",
    "draft-12",
    "prism",
    "tube-70",
    "thin-plate",
    "two-by-three",
    "crossing",
)
# Count source subtractive operations. The grid consists of two linear patterns.
A6_COUNTS = (1, 1, 1, 1, 1, 0, 0, 1, 4, 2, 2)
START = dict(train=0, dev=5000000, test=6000000, held=7000000, audit=8000000, extra=9000000)
SIZE = dict(train=1000, dev=1000, test=2000, held=320, audit=264, extra=264)
LEVELS = (10, 30)


def signature(code):
    stock, groups, _ = readable.split(code)
    return hashlib.sha256(json.dumps(stock + sorted(groups)).encode()).digest()


def extra(i, *, domain=572):
    """Independent realizations of A6 descriptions. No reference program is presumed."""
    kind = A6[i // 24]
    rng = np.random.default_rng([domain, i])
    w, length, h = rng.uniform([68, 62, 24], [100, 92, 42])
    r = float(rng.uniform(7, 11))
    t = float(rng.uniform(5, 9))
    top = h / 2

    def disk(radius, z=-top - 1, d=h + 2):
        return cq.Workplane("XY", origin=(0, 0, z)).circle(radius).extrude(d)

    def block(x, y, z, a, b, c):
        return cq.Workplane("XY", origin=(x, y, z)).rect(a, b).extrude(c)

    box = block(0, 0, -top, w, length, h)
    if kind == "L-bracket":
        obj = box.cut(block(t / 2 + 0.5, 0, t - top, w - t + 1, length + 2, h))
    elif kind == "hex-pocket":
        obj = box.cut(cq.Workplane("XY", origin=(0, 0, top - t)).polygon(6, 3 * r).extrude(t + 1))
    elif kind == "D-hole":
        obj = box.cut(disk(r).intersect(block(-r / 2, 0, -top - 1, 2 * r, 3 * r, h + 2)))
    elif kind == "ring-groove":
        obj = box.cut(
            cq.Workplane("XY", origin=(0, 0, top - t)).circle(2 * r).circle(r).extrude(t + 1)
        )
    elif kind == "edge-notch":
        obj = box.cut(block(w / 2, 0, -top - 1, 2 * r, 1.5 * r, h + 2))
    elif kind == "draft-12":
        obj = cq.Workplane("XY", origin=(0, 0, -top)).rect(w, length).extrude(h, taper=12)
    elif kind == "prism":
        obj = cq.Workplane("XY", origin=(0, 0, -top)).polygon(3, w).extrude(h)
    elif kind == "tube-70":
        obj = disk(w / 2, -top, h).cut(disk(0.7 * w / 2))
    elif kind in ("thin-plate", "two-by-three"):
        height = 8 if kind == "thin-plate" else h
        obj = block(0, 0, -height / 2, w, length, height)
        xs = (-w / 4, w / 4) if kind == "thin-plate" else (-w / 4, 0, w / 4)
        for x in xs:
            for y in (-length / 4, length / 4):
                obj = obj.cut(disk(r / 2).translate((x, y, 0)))
    else:
        require(kind == "crossing", "unexpected control")
        side = cq.Workplane("YZ", origin=(-w / 2 - 1, 0, 0)).circle(r * 0.75).extrude(w + 2)
        obj = box.cut(disk(r)).cut(side)
    shape = obj.val().translate(tuple(rng.uniform(-25, 25, 3)))
    require(shape.isValid() and len(shape.Solids()) == 1 and shape.Volume() > 0, "invalid control")
    return program.tessellate(shape)


def plan(split):
    require(split in ("dev", "test"), "unknown split")
    for label in ("train", "dev") if split == "dev" else ("test", "held", "audit", "extra"):
        for i in range(SIZE[label]):
            yield label, i


def keys(label, i):
    levels = LEVELS if label in ("audit", "extra") else (None,)
    return [(label + (str(n) if n else ""), f"{label}-{i:04d}-{n or 0}", n) for n in levels]


def panel_names(split):
    return [key for label, i in plan(split) for _, key, _ in keys(label, i)]


def freeze(path, value):
    if path.exists():
        require(read_unique(path) == value, "changed sealed artifact")
    else:
        # Exclusive publication also prevents concurrent independent selections.
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        write(tmp, value)
        try:
            os.link(tmp, path)
        except FileExistsError:
            require(read_unique(path) == value, "conflicting sealed artifact")
        finally:
            tmp.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def train_shard(directory, start):
    return [row[0] for row in readable.load(directory, start)]


def generate(directory, label, i, train_code):
    index = START[label] + i
    group = ""
    if label == "train":
        truth = train_code
        tri = program.triangles(truth)
    elif label == "audit":
        truth = challenge(i)
        tri = program.triangles(truth)
        group = AUDIT[i // 24]
    elif label == "extra":
        truth = None
        tri = extra(i)
        group = A6[i // 24]
    else:
        held = label == "held"
        truth, tri = readable.sample(index, held=held)
        group = programs.HOLDOUTS[index % 5] if held else ""
        require(
            programs.holdouts(truth) == ((group,) if held else ()), "unexpected split membership"
        )
    if truth is not None:
        require(readable.canonical(truth) == truth, "noncanonical target")
    count = sum(r[0] in program.CUTS for r in truth) if truth else A6_COUNTS[i // 24]
    target = metrics.reference(tri)
    # Independent registration and sensor streams even for the first 1,000 training designs.
    clean = readable.clean(tri, 570000000 + index)
    for panel, key, noise in keys(label, i):
        obs = readable.noisy(clean, 580000000 + index, noise=None if noise is None else noise / 100)
        meta = dict(
            panel=panel,
            group=group,
            truth=truth,
            cuts=count,
            typed=truth is not None,
            scopes=metrics.scopes(truth) if label == "dev" else [],
            camera=camera.camera_digest(obs),
        )
        arrays = {k: obs[k] for k in camera.CAMERA_FIELDS}
        arrays.update({"target_" + k: target[k] for k in camera.CAMERA_FIELDS})
        path = directory / (key + ".npz")
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, metadata=json.dumps(meta, allow_nan=False), **arrays)
        tmp.replace(path)


@lru_cache(maxsize=1)
def package_sensor():
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (zone / "type").read_text().strip() == "x86_pkg_temp":
                return zone / "temp"
        except OSError:
            continue
    return None


def cool():
    """Wait outside all case deadlines on thermally constrained Linux hosts."""
    sensor = package_sensor()
    if sensor is not None:
        try:
            if int(sensor.read_text()) >= 93000:
                while int(sensor.read_text()) >= 91000:
                    # Each inference is short. Recheck the sensor promptly when a burst ends.
                    time.sleep(0.25)
        except (OSError, ValueError):
            return


def prepare_one(job):
    root, label, i = job
    directory = root / "eval" / "panel"
    paths = [directory / (key + ".npz") for _, key, _ in keys(label, i)]
    if not all(p.is_file() for p in paths):
        cool()
        code = None
        if label == "train":
            code = train_shard(root / "train", i - i % readable.SHARD)[i % readable.SHARD]
        deadline.bounded(300, generate, directory, label, i, code)
    return {p.stem: digest(p) for p in paths}


def read(root, key, sha, *, target=True):
    path = root / "eval" / "panel" / (key + ".npz")
    require(digest(path) == sha, "changed panel")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        obs = {k: data[k] for k in camera.CAMERA_FIELDS}
        view = {k: data["target_" + k] for k in camera.CAMERA_FIELDS} if target else None
    require(camera.camera_digest(obs) == meta["camera"], "changed observation")
    return meta, obs, view


def sealed(root, split):
    result = read_unique(root / "eval" / (split + ".json"))
    require(set(result) == set(panel_names(split)), "missing or extra panel cases")
    return result


def _ordered(pool, jobs, window):
    pending = deque()
    for fn, job in jobs:
        pending.append(pool.submit(fn, job))
        if len(pending) >= window:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def pooled(fn, jobs, workers, init=None, args=()):
    with ProcessPoolExecutor(workers, initializer=init, initargs=args) as pool:
        for n, value in enumerate(_ordered(pool, ((fn, job) for job in jobs), workers * 5), 1):
            if n % 100 == 0:
                print("completed", n, flush=True)
            yield value


def warm():
    disable_crash_dumps()
    # Compile only the numerical raster loop here, before per-case fork.
    camera.render(np.zeros((1, 3, 3)), dict(center_mm=np.zeros(3), pitch_mm=1.0))


def prepare(root, split, workers):
    folder(root / "eval" / "panel")
    # Freeze sampler bytes before the first case. Isolate old captures after a sampler change.
    freeze(
        root / "eval" / "generator.json",
        dict(source=[digest(Path(m.__file__)) for m in (programs, readable, camera, program)]),
    )
    seal = {}
    for batch in pooled(prepare_one, ((root, *p) for p in plan(split)), workers, warm):
        seal.update(batch)
    require(set(seal) == set(panel_names(split)), "incomplete panel")
    cameras = set()
    seen = set()
    for label, i in plan(split):
        pair = []
        for panel, key, _ in keys(label, i):
            meta, obs, view = read(root, key, seal[key])
            require(
                meta["panel"] == panel and meta["camera"] not in cameras,
                "unpaired or repeated case",
            )
            camera.validate_observation(view)
            cameras.add(meta["camera"])
            pair.append((meta, obs, view))
        if len(pair) == 2:
            a, b = pair
            require(
                a[0]["truth"] == b[0]["truth"]
                and camera.camera_digest(a[2]) == camera.camera_digest(b[2]),
                "changed paired truth",
            )
            require(
                all(
                    np.array_equal(a[1][k], b[1][k])
                    for k in ("mask", "negative_mask", "pitch_mm", "center_mm")
                ),
                "unpaired scan",
            )
        if pair[0][0]["truth"] is not None:
            sig = signature(pair[0][0]["truth"])
            require(sig not in seen, "repeated typed program")
            seen.add(sig)
    freeze(root / "eval" / (split + ".json"), seal)
    print("sealed", len(seal), flush=True)


def pool64(obs):
    """Adapt only the historical 64² rule baseline. Keep support with >=2 of 4 hits."""
    small = dict(center_mm=obs["center_mm"], pitch_mm=2 * obs["pitch_mm"])
    for prefix in camera.VIEWS:

        def total(field):
            return obs[prefix + field].reshape(3, 64, 2, 64, 2).sum((2, 4))

        count = total("mask")
        small[prefix + "mask"] = count >= 2
        small[prefix + "depth_mm"] = np.where(
            count >= 2, total("depth_mm") / np.maximum(count, 1), 0
        )
    return small


def retrieve(root, seal, split):
    """96k fixed clean bank, both poses. Check split overlap while streaming references."""
    path = root / "eval" / ("retrieval-" + split + ".json")
    if path.exists():
        return read_unique(path)
    queries, centers, train, forbidden = [], [], [], set()
    for key, sha in seal.items():
        meta, obs, _ = read(root, key, sha, target=False)
        if meta["panel"] == "train":
            train.append(meta["truth"])
        elif meta["truth"] is not None:
            forbidden.add(signature(meta["truth"]))
        queries.append(describe(obs))
        centers.append(obs["center_mm"])
    q = np.vstack(queries)
    best = np.full(len(q), np.inf)
    found = [None] * len(q)
    for start in range(0, 96000, readable.SHARD):
        cool()
        records = readable.load(root / "train", start)
        require(len(records) == readable.SHARD, "short retrieval shard")
        for i, (code, _) in enumerate(records, start):
            require(
                not programs.holdouts(code) and signature(code) not in forbidden,
                "overlapping split",
            )
            if split == "dev" and i < 1000:
                require(train[i] == code, "training rescan label mismatch")
        pairs = [(code, obs) for code, poses in records for obs in poses]
        views = {k: np.stack([obs[k] for _, obs in pairs]) for k in camera.CAMERA_FIELDS}
        x = describe(views)
        distances = (x * x).sum(1) - 2 * (q @ x.T)
        for j, i in enumerate(distances.argmin(1)):
            if distances[j, i] < best[j]:
                best[j] = distances[j, i]
                code, obs = pairs[i]
                move = (np.asarray(code[-1][1:]) + centers[j] - obs["center_mm"]).tolist()
                found[j] = code[:-1] + [["move", *move]]
        if start % 6400 == 0:
            print("retrieval", start, flush=True)
    require(all(found), "missing retrieval")
    result = dict(zip(seal, found, strict=True))
    freeze(path, result)
    return result


def initialize(checkpoint, passes):
    warm()
    from formacad.solvers import tool_rays

    # Compile numerical ray costs once per worker, outside per-part fit timing.
    tool_rays._cost(np.empty((0, 8)), np.empty((0, 2)), 0, 1.0, 1.0, 0.0, 0.0)
    if checkpoint:
        import torch
        from formacad.models import program as network

        global model
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        model = network.load(checkpoint, passes=passes)


def predict(obs):
    from formacad.models import program as network

    return network.predict(model, obs)


def safe_grade(truth, code, target):
    if code is None:
        return metrics.empty()
    try:
        return deadline.bounded(90, metrics.grade, truth, code, target_view=target)
    except (TimeoutError, RuntimeError) as exc:
        return dict(metrics.empty(), failure=type(exc).__name__)


def prediction(path, sha, obs):
    """Claim the single test inference before entering native code.

    After interruption, reuse the durable draft. A claim without a draft is a
    failed attempt. The caller holds the run lock so no other writer is live.
    """
    saved = path.with_suffix(".draft")
    claim = path.with_suffix(".claim")
    if saved.exists():
        result = read_unique(saved)
        require(result["sha"] == sha, "changed prediction input")
        return result
    if claim.exists():
        result = dict(sha=sha, raw=None, failure="interrupted")
    else:
        with claim.open("x") as stream:
            stream.write(sha)
        try:
            result = dict(sha=sha, raw=deadline.bounded(180, predict, obs))
        except (TimeoutError, RuntimeError) as exc:
            result = dict(sha=sha, raw=None, failure=type(exc).__name__)
    freeze(saved, result)
    return result


def score_one(job):
    root, output, key, sha, fit, neighbor = job
    path = output / (key + ".json")
    if path.exists():
        row = read_unique(path)
        require(row["sha"] == sha, "changed case")
        return row
    cool()
    meta, obs, target = read(root, key, sha)
    truth = meta.pop("truth")
    row = dict(**meta, sha=sha, scores={}, drafts={})
    if neighbor is not None:
        drafts = dict(a=study.FIXED, b=study.box(obs), c=neighbor)
        try:
            drafts["d"] = deadline.bounded(90, study.rules, stock_family, pool64(obs))
        except (TimeoutError, RuntimeError) as exc:
            row["failure"] = type(exc).__name__
            drafts["d"] = None
    else:
        saved = prediction(path, sha, obs)
        raw = saved["raw"]
        if "failure" in saved:
            row["failure"] = saved["failure"]
        drafts = dict(e=raw)
        if fit:
            final = raw
            info = dict(accepted=False, fit_accepted=False)
            if raw is not None:
                cool()
                try:
                    final, info = program_fit.refine(raw, obs)
                except Exception as exc:
                    info["failure"] = type(exc).__name__
            if final != raw:
                require(info["fit_accepted"] and info["final"] < info["initial"], "ungated fit")
            drafts["f"] = final
            row["fit"] = info
    row["drafts"] = drafts
    for name, code in drafts.items():
        if name == "f" and code == drafts["e"]:
            row["scores"]["f"] = row["scores"]["e"]
        else:
            row["scores"][name] = safe_grade(truth, code, target)
    freeze(path, row)
    return row


def label(arm, count, seed):
    return f"{arm}-{count}-{seed}"


def checked_model(root, arm, count, seed):
    import torch

    path = root / "models" / (label(arm[0], count, seed) + ".pt")
    summary = torch.load(path, map_location="cpu", weights_only=True)["summary"]
    require(
        (summary["arm"], summary["programs"], summary["seed"], summary["examples"])
        == (arm[0], count, seed, 600000),
        "wrong or incomplete checkpoint",
    )
    require(5000000 <= summary["parameters"] <= 8000000, "unexpected model size")
    for folder_name, expected in zip(
        ("train", "prefix") if arm == "B" else ("train",), summary["sha256"], strict=True
    ):
        entries = read_unique(root / folder_name / f"manifest-{count}.json")
        require(
            [entry["start"] for entry in entries] == list(range(0, count, readable.SHARD)),
            "incomplete training release",
        )
        value = hashlib.sha256(
            b"".join(bytes.fromhex(entry["sha256"]) for entry in entries)
        ).hexdigest()
        require(value == expected, "wrong training release")
    return path


def score(root, split, workers, arm=None, count=None, seed=None):
    if split == "test":
        chosen = locked(root)
        if arm:
            require(
                (arm, count) == (chosen["winner"], chosen["count"]) and seed in metrics.SEEDS,
                "test restricted to selected final seeds",
            )
        check_split(root, chosen["count"])
    name = label(arm, count, seed) if arm else "base"
    lock = root / "eval" / (name + "-" + split + ".lock")
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _score(root, split, workers, arm, count, seed)


def check_split(root, count):
    """Check all training labels actually used, including the 192k branch."""
    path = root / "eval" / "independent.json"
    provenance = dict(
        count=count, **{s: digest(root / "eval" / (s + ".json")) for s in ("dev", "test")}
    )
    if path.exists():
        require(read_unique(path) == provenance, "changed independent panels")
        return
    seen = set()
    train = []
    for split in ("dev", "test"):
        for key, sha in sealed(root, split).items():
            meta, _, _ = read(root, key, sha, target=False)
            if meta["panel"] == "train":
                train.append(meta["truth"])
            elif meta["truth"] is not None and meta["panel"] != "audit30":
                sig = signature(meta["truth"])
                require(sig not in seen, "overlap between development and test")
                seen.add(sig)
    require(len(train) == 1000, "missing rescans")
    for start in range(0, count, readable.SHARD):
        with np.load(root / "train" / f"shard-{start:06d}.npz", allow_pickle=False) as data:
            codes = [json.loads(s) for s in data["program"]]
        require(len(codes) == readable.SHARD, "short training shard")
        for i, code in enumerate(codes, start):
            sig = signature(code)
            require(sig not in seen and not programs.holdouts(code), "leaked training label")
            seen.add(sig)
            if i < 1000:
                require(code == train[i], "unmatched rescan")
    freeze(path, provenance)


def _score(root, split, workers, arm, count, seed):
    seal = sealed(root, split)
    bank = None
    checkpoint = None
    passes = None
    name = "base"
    if arm:
        checkpoint = checked_model(root, arm, count, seed)
        name = label(arm, count, seed)
        passes = int(arm[1:]) if arm.startswith("C") else None
    else:
        bank = retrieve(root, seal, split)
        require(set(bank) == set(seal), "unpaired retrieval")
    output = root / "eval" / name / split
    folder(output)
    sources = [
        Path(__file__),
        Path(metrics.__file__),
        Path(study.__file__),
        Path(camera.__file__),
        Path(program.__file__),
        Path(deadline.__file__),
    ]
    if checkpoint:
        from formacad.models import program as network

        sources.append(Path(network.__file__))
        if split == "test":
            from formacad.solvers import surface_fit, tool_rays

            sources.extend(
                [Path(program_fit.__file__), Path(surface_fit.__file__), Path(tool_rays.__file__)]
            )
    else:
        sources.extend(
            [Path(stock_family.__file__), Path(__file__).with_name("check_compositions.py")]
        )
    binding = dict(
        sources=[digest(p) for p in sources],
        arm=arm,
        count=count,
        seed=seed,
        passes=passes,
        seal=digest(root / "eval" / (split + ".json")),
        weights=digest(checkpoint) if checkpoint else None,
        retrieval=digest(root / "eval" / ("retrieval-" + split + ".json")) if bank else None,
    )
    freeze(output / "binding.json", binding)
    jobs = (
        (root, output, key, sha, split == "test", bank[key] if bank else None)
        for key, sha in seal.items()
    )
    rows = pooled(score_one, jobs, workers, initialize, (checkpoint, passes))
    stats = metrics.summarize(rows)
    require(
        sum(
            stats[p]["n"]
            for p in (
                ("train", "dev")
                if split == "dev"
                else ("test", "held", "audit10", "audit30", "extra10", "extra30")
            )
        )
        == len(seal),
        "incomplete evaluation",
    )
    freeze(output / "summary.json", stats)


def verified(root, name, split):
    output = root / "eval" / name / split
    binding = read_unique(output / "binding.json")
    require(binding["seal"] == digest(root / "eval" / (split + ".json")), "changed panel seal")
    if name != "base":
        args = tuple(binding[k] for k in ("arm", "count", "seed"))
        require(
            name == label(*args) and binding["weights"] == digest(checked_model(root, *args)),
            "changed model",
        )
    else:
        require(
            binding["retrieval"] == digest(root / "eval" / ("retrieval-" + split + ".json")),
            "changed retrieval",
        )
    seal = sealed(root, split)

    def rows():
        for key, sha in seal.items():
            row = read_unique(output / (key + ".json"))
            require(row["sha"] == sha, "changed row binding")
            yield row

    stats = metrics.summarize(rows())
    require(stats == read_unique(output / "summary.json"), "stored summary mismatch")
    return stats


def comparisons(with_c):
    return [("A", 24000), ("A", 48000), ("A", 96000), ("B", 96000)] + (
        [("C6", 96000), ("C12", 96000)] if with_c else []
    )


def choose(root, with_c):
    stats = {}
    evidence = {}
    for arm, count in comparisons(with_c):
        name = label(arm, count, 5700)
        result = verified(root, name, "dev")
        if count == 96000:
            stats[arm] = result
        output = root / "eval" / name / "dev"
        evidence[name] = [digest(output / k) for k in ("summary.json", "binding.json")]
    chosen = dict(**metrics.select(stats), with_c=with_c, evidence=evidence)
    freeze(root / "eval" / "selection.json", chosen)
    return chosen


def locked(root):
    path = root / "eval" / "selection.json"
    require(path.is_file(), "select on development first")
    return choose(root, read_unique(path)["with_c"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "task",
        choices=[
            "prepare-dev",
            "prepare-test",
            "base-dev",
            "base-test",
            "dev",
            "select",
            "final",
            "report",
        ],
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--arm", choices=["A", "B", "C"], default="A")
    parser.add_argument("--count", type=int, default=96000)
    parser.add_argument("--seed", type=int, default=5700)
    parser.add_argument("--passes", type=int, choices=[6, 12], default=6)
    parser.add_argument("--with-c", action="store_true")
    args = parser.parse_args()
    disable_crash_dumps()
    os.umask(0o077)
    root = args.root.resolve()
    folder(root / "eval")
    task = args.task
    if task.startswith("prepare-"):
        prepare(root, task.split("-")[1], args.workers)
    elif task.startswith("base-"):
        split = task.split("-")[1]
        score(root, split, args.workers)
    elif task == "dev":
        arm = args.arm + (str(args.passes) if args.arm == "C" else "")
        require(
            args.seed == 5700 and (arm, args.count) in comparisons(True), "unexpected selection arm"
        )
        score(root, "dev", args.workers, arm, args.count, args.seed)
    elif task == "select":
        result = choose(root, args.with_c)
        print(json.dumps({k: v for k, v in result.items() if k != "evidence"}))
    elif task == "final":
        require(args.seed in metrics.SEEDS, "unexpected final seed")
        chosen = locked(root)
        for split in ("dev", "test"):
            score(root, split, args.workers, chosen["winner"], chosen["count"], args.seed)
    else:
        from scripts.report_readability import report

        print(report(root))


if __name__ == "__main__":
    main()
