"""Frozen camera-to-program evaluation. Only aggregate counts may leave private storage."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from formacad.data import camera, programs
from formacad.data.private_io import disable_crash_dumps, private_output, read_unique
from formacad.eval import mixed_review, programs as study
from formacad.kernel import program
from formacad.kernel.axial_program import require
from formacad.solvers import program_fit, stock_family

SEEDS = (5601, 5602, 5603)
HELD = ("polygon-slot", "cylinder-pocket", "box-sink", "three-kinds", "orbit-five")
AUDIT = (
    "blind-pocket",
    "orbit-four",
    "line-three",
    "chamfer-bore",
    "top-right",
    "fillet-only",
    "right-front",
    "four-blind",
    "hex-bore",
    "draft-bore",
    "offset-blind",
)
SIZE = 24000


def challenge(index, *, domain=560):
    """Independent reconstructions of the eleven descriptions. Evaluation only."""
    rng = np.random.default_rng([domain, index])
    draw = rng.uniform
    w, length, h = draw(76, 108), draw(65, 94), draw(29, 48)
    diameter, depth = draw(7, 12), draw(9, 20)
    box = ["box", w, length, h]
    bore = ["through", "top", 0, 0, draw(15, 26)]
    side = ["blind", "right", 0, 0, diameter, depth]
    code = [
        [box, ["blind", "top", -18, 0, diameter, depth], ["pocket", "top", 18, 0, 18, 12, depth]],
        [box, ["blind", "top", 21, 0, diameter, depth], ["circular", 4]],
        [box, ["blind", "top", -15, 0, diameter, depth], ["linear", 3, 15, 0]],
        [box, ["chamfer", "top", 2.5], bore],
        [box, bore, side],
        [box, ["fillet", "top", 3]],
        [box, side, ["blind", "front", 0, 0, diameter, depth]],
        [box, *[["blind", "top", x, y, diameter, depth] for x in (-20, 20) for y in (-14, 14)]],
        [["polygon", 6, w, h], bore],
        [["cylinder", w, h], ["draft", 3], bore],
        [box, ["blind", "top", draw(10, 18), draw(-10, 10), draw(14, 22), draw(4, 7)]],
    ][index // 24]
    return code + [["move", *draw(-25, 25, 3).tolist()]]


def plan():
    for label, n in (
        ("train", 2000),
        ("fresh", 2000),
        ("held", 320),
        ("audit", 264),
        ("legacy", 192),
    ):
        for i in range(n):
            yield label, i


def keys(label, i):
    groups = {
        "held": HELD[i % 5],
        "audit": AUDIT[(i // 24) % 11],
        "legacy": mixed_review.GROUPS[(i // 64) % 3],
    }
    group = groups.get(label, "all")
    if label == "legacy":
        return [(name, group, 64) for name in ("anchor10", "mixed10")]
    return [(label, group, n) for n in ((128,) if label == "train" else (128, 64))]


def names(label, i):
    return [f"{name}-{n}-{i:04d}" for name, _, n in keys(label, i)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, allow_nan=False, sort_keys=True))
    tmp.replace(path)


def create(job):
    root, label, i = job
    paths = [root / (name + ".npz") for name in names(label, i)]
    if not all(p.exists() for p in paths):
        edit = None
        rejected = 0
        if label == "legacy":
            target, anchor, edit = mixed_review.example(
                mixed_review.GROUPS[i // 64], i % 64, 5300000
            )
            truth = program.from_legacy(target)
            images = [anchor, programs.capture(program.triangles(truth), 5600000 + i, 0.10)]
        else:
            seed = dict(train=0, fresh=1000000, held=2000000, audit=3000000)[label] + i
            with TemporaryDirectory() as tmp:
                if label == "audit":
                    truth = challenge(i)
                    shape = program.build(truth)
                    program.reopen(shape, Path(tmp) / "audit.step")
                    tri = program.tessellate(shape)
                else:
                    truth, tri, rejected = programs._sample(seed, label == "held", Path(tmp))
            images = [
                programs.capture(tri, seed, 0.10 if label == "audit" else None, resolution=n)
                for _, _, n in keys(label, i)
            ]
        for path, obs, (panel, group, n) in zip(paths, images, keys(label, i), strict=True):
            meta = dict(
                panel=panel, group=group, resolution=n, truth=truth, edit=edit, rejected=rejected
            )
            temp = path.with_suffix(".partial")
            with temp.open("wb") as stream:
                np.savez(
                    stream, metadata=json.dumps(meta), **{k: obs[k] for k in camera.CAMERA_FIELDS}
                )
            temp.replace(path)
    return {p.stem: digest(p) for p in paths}


def read(root, key, seal=None):
    path = root / (key + ".npz")
    if seal is not None:
        require(digest(path) == seal[key], "changed evaluation capture")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        obs = {k: data[k] for k in camera.CAMERA_FIELDS}
    camera.validate_observation(obs)
    return meta, obs


def signature(code):
    return json.dumps([r for r in code if r[0] not in ("move", "yaw")])


def check_panel(root, seal, train):
    expected = [name for job in plan() for name in names(*job)]
    require(set(seal) == set(expected), "incomplete panel")
    seen = set()
    count = 0
    for codes, views in programs.shards(train):
        for j, code in enumerate(codes):
            seen.add(signature(code))
            if count < 2000:
                meta, obs = read(root, names("train", count)[0], seal)
                source = {k: v[j] for k, v in views.items()}
                require(
                    meta["truth"] == code
                    and camera.camera_digest(obs) == camera.camera_digest(source),
                    "training regeneration mismatch",
                )
            count += 1
    require(count == len(seen) == SIZE, "unexpected training bank")
    retries = Counter()
    for label, i in plan():
        if label == "train":
            continue
        records = [read(root, key, seal)[0] for key in names(label, i)]
        for record, (panel, group, resolution) in zip(records, keys(label, i), strict=True):
            require(
                (record["panel"], record["group"], record["resolution"])
                == (panel, group, resolution),
                "unexpected evaluation stratum",
            )
        truth = records[0]["truth"]
        if label in ("fresh", "held"):
            expected_flags = (programs.HOLDOUTS[i % 5],) if label == "held" else ()
            require(programs.holdouts(truth) == expected_flags, "unexpected split membership")
        require(all(r["truth"] == truth for r in records), "unpaired designs")
        sig = signature(truth)
        require(sig not in seen, "duplicate or leaked design")
        seen.add(sig)
        retries[label] += records[0]["rejected"]
    return dict(retries=dict(retries), regenerated=2000, unique=len(seen))


def compare_legacy(root, previous):
    """Optional byte-level camera replay check against the sealed historical panel."""
    seal = read_unique(root / "panel" / "seal.json")
    previous_seal = read_unique(previous / "seal.json")
    count = 0
    for i in range(192):
        for j, key in enumerate(names("legacy", i)):
            meta, obs = read(root / "panel", key, seal)
            index = 4 * i + j
            path = previous / f"{index:04d}.npz"
            require(digest(path) == previous_seal[index], "changed historical capture")
            with np.load(path, allow_pickle=False) as data:
                require(
                    json.loads(str(data["metadata"]))
                    == [meta[k] for k in ("panel", "group", "truth", "edit")],
                    "changed historical target",
                )
                require(
                    camera.camera_digest(obs)
                    == camera.camera_digest({k: data[k] for k in camera.CAMERA_FIELDS}),
                    "changed historical camera",
                )
            count += 1
    return count


def fields(code):
    """Whole-design component accuracy, without padding credit or slot order dependence."""
    cuts = [r for r in code if r[0] in program.CUTS]
    ops = [r[0] for r in code]
    return dict(
        stock=tuple(code[0][:2] if ops[0] == "polygon" else code[0][:1]),
        draft="draft" in ops,
        edge=sorted(r[:2] for r in code if r[0] in program.EDGES),
        count=len(cuts),
        kind=sorted(r[0] for r in cuts),
        face=sorted(r[1] for r in cuts),
        pattern=sorted(r[:2] for r in code if r[0] in program.PATTERNS),
        yaw="yaw" in ops,
    )


def diagnostics(truth, raw):
    expected = fields(truth)
    actual = fields(raw) if raw else {}
    return {k: int(actual.get(k) == v) for k, v in expected.items()}


def grade(truth, code, edit):
    # Short circuit only impossible complete successes. Exact still requires a valid solid.
    result = dict(executable=0, exact=0, complete=0)
    if code is None:
        return result
    try:
        shape = program.build(code)
        result["executable"] = 1
        diff = study.errors(truth, code)
        result["exact"] = int(diff is not None)
        if study.close(diff):
            with TemporaryDirectory() as tmp:
                program.reopen(shape, Path(tmp) / "source.step")
                if edit:
                    changed = study.change(code, edit)
                    program.roundtrip(changed, Path(tmp) / "edited.step")
                    if not study.close(study.errors(study.change(truth, edit), changed)):
                        return result
            result["complete"] = 1
    except Exception as exc:
        result["failure"] = type(exc).__name__
    return result


def folder(path):
    require(
        not any((p / ".git").exists() for p in (path.resolve(), *path.resolve().parents)),
        "private directory required",
    )
    if not path.exists():
        private_output(path)


def prepare(root, workers):
    panel = root / "panel"
    folder(panel)
    seal = {}
    with ProcessPoolExecutor(workers) as pool:
        jobs = ((panel, *job) for job in plan())
        for i, batch in enumerate(pool.map(create, jobs, buffersize=workers * 4), 1):
            seal.update(batch)
            if i % 100 == 0:
                print(i, flush=True)
    path = panel / "seal.json"
    if path.exists():
        require(read_unique(path) == seal, "panel changed")
    else:
        write(path, seal)


def describe(obs):
    # Same physical frame descriptor for either resolution, including pitch
    # converted to the equivalent 64-ray grid. Never resample target geometry.
    pitch = np.atleast_1d(obs["pitch_mm"]).astype("f4")
    n = obs["mask"].shape[-1]
    require(n in (64, 128), "unsupported resolution")
    grids = []
    for prefix in camera.VIEWS:
        for name, scale in (("mask", 1), ("depth_mm", 0.03)):
            value = np.asarray(obs[prefix + name], dtype="f4").reshape(
                len(pitch), 3, 8, n // 8, 8, n // 8
            )
            grids.append(value.mean((3, 5)).reshape(len(pitch), -1) * scale)
    return np.column_stack([*grids, pitch * 3 * (n - 2) / 62])


def retrieve(root, keys, seal):
    queries = []
    centers = []
    for key in keys:
        _, obs = read(root / "panel", key, seal)
        queries.append(describe(obs))
        centers.append(obs["center_mm"])
    q = np.vstack(queries)
    best = np.full(len(q), np.inf)
    found = [None] * len(q)
    count = 0
    for codes, views in programs.shards(root / "train"):
        count += len(codes)
        x = describe(views)
        distances = (x * x).sum(1) - 2 * (q @ x.T)
        for j, i in enumerate(distances.argmin(1)):
            if distances[j, i] < best[j]:
                best[j] = distances[j, i]
                shift = centers[j] - views["center_mm"][i]
                move = (np.asarray(codes[i][-1][1:]) + shift).tolist()
                found[j] = codes[i][:-1] + [["move", *move]]
    require(count == SIZE and all(found), "incomplete retrieval")
    return found


def initialize(checkpoint):
    disable_crash_dumps()
    global model
    if checkpoint:
        import torch
        from formacad.models import program as network

        torch.set_num_threads(1)
        model = network.load(checkpoint)


def evaluate(job):
    root, key, sha, arm, neighbor = job
    path = root / arm / (key + ".json")
    if path.exists():
        row = read_unique(path)
        require(row["sha"] == sha, "changed observation")
        return row
    meta, obs = read(root / "panel", key, {key: sha})
    truth, edit = meta["truth"], meta["edit"]
    row = dict(
        sha=sha,
        panel=meta["panel"],
        group=meta["group"],
        resolution=meta["resolution"],
        stock=truth[0][0],
        camera=camera.camera_digest(obs),
    )
    if arm == "base":
        # The historical rules operate only on their native 64-ray grid.
        legacy = (
            obs
            if meta["resolution"] == 64
            else read(root / "panel", key.replace("-128-", "-64-"))[1]
        )
        drafts = dict(
            a=study.FIXED, b=study.box(obs), c=neighbor, d=study.rules(stock_family, legacy)
        )
    else:
        from formacad.models import program as network

        try:
            raw = network.predict(model, obs)
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            raw = None
            row["decode_error"] = type(exc).__name__
        row["fields"] = diagnostics(truth, raw)
        row["fields"]["structural"] = int(raw is not None and study.errors(truth, raw) is not None)
        drafts = dict(e=raw)
        if meta["panel"] != "train":
            final = raw
            info = dict(accepted=False, fit_accepted=False)
            if raw:
                try:
                    final, info = program_fit.refine(raw, obs)
                except Exception as exc:
                    info["failure"] = type(exc).__name__
            if final != raw:
                require(info["fit_accepted"] and info["final"] < info["initial"], "ungated fit")
            row["fit"] = info
            drafts["f"] = final
    scores = {}
    for name, code in drafts.items():
        scores[name] = (
            scores["e"] if name == "f" and code == drafts["e"] else grade(truth, code, edit)
        )
    row.update(scores=scores, drafts=drafts)
    write(path, row)
    return row


def summarize(rows):
    totals = defaultdict(Counter)
    for row in rows:
        panel = f"{row['panel']}-{row['resolution']}"
        groups = [panel]
        if row["group"] != "all":
            groups.append(panel + "/" + row["group"])
        elif row["panel"] == "fresh":
            groups.append(panel + "/" + row["stock"])
        scores = row["scores"]
        values = Counter(n=1, **row.get("fields", {}))
        for name, score in scores.items():
            for metric in ("executable", "exact", "complete"):
                values[name + "_" + metric] = score[metric]
        if "f" in scores:
            before, after = scores["e"]["complete"], scores["f"]["complete"]
            accepted = int(row["fit"]["accepted"])
            values.update(
                dict(
                    accepted=accepted,
                    returned=accepted * after,
                    returned_exact=accepted * scores["f"]["exact"],
                    changed=int(row["fit"]["fit_accepted"]),
                    lost=int(before > after),
                    gained=int(after > before),
                )
            )
        for group in groups:
            totals[group].update(values)
    return {key: dict(value) for key, value in totals.items()}


def gates(base, rows):
    fresh, train = rows["fresh-128"], rows["train-128"]
    held = [rows["held-128/" + k] for k in HELD]
    audit = [rows["audit-128/" + k] for k in AUDIT]
    require(
        fresh["n"] == train["n"] == 2000
        and all(r["n"] == 64 for r in held)
        and all(r["n"] == 24 for r in audit),
        "incomplete denominators",
    )
    declines = [
        k for k, r in rows.items() if "f_complete" in r and r["f_complete"] < r["e_complete"]
    ]
    return dict(
        a=fresh["e_exact"] >= 1700 and fresh["f_complete"] >= 1000,
        b=all(r["e_exact"] >= 45 and r["f_complete"] >= 23 for r in held),
        c=all(
            rows[k]["n"] == base[k]["n"] == 192
            and rows[k]["f_complete"] + 9 >= base[k]["d_complete"]
            for k in ("anchor10-64", "mixed10-64")
        ),
        d=sum(r["e_exact"] >= 12 for r in audit) >= 8,
        e=fresh["accepted"] >= 1400 and 100 * fresh["returned"] >= 95 * fresh["accepted"],
        declines=sorted(declines),
        underfit=fresh["e_exact"] < 1400 and train["e_exact"] < 1600,
        gap_over_ten_points=train["e_exact"] - fresh["e_exact"] > 200,
    )


def run(root, arm, workers):
    panel = root / "panel"
    seal = read_unique(panel / "seal.json")
    if arm == "verify":
        result = check_panel(panel, seal, root / "train")
        result["training"] = programs.verify(root / "train", SIZE)
        result["seal"] = digest(panel / "seal.json")
        write(root / "verified.json", result)
        print(json.dumps(result))
        return
    require(
        read_unique(root / "verified.json")["seal"] == digest(panel / "seal.json"),
        "verify panel first",
    )
    if arm == "report":
        print(report(root))
        return
    out = root / arm
    folder(out)
    checkpoint = None if arm == "base" else root / "models" / (arm + ".pt")
    if checkpoint:
        import torch
        from formacad.models import program as network

        summary = torch.load(checkpoint, map_location="cpu", weights_only=True)["summary"]
        require(str(summary["seed"]) == arm and summary["programs"] == SIZE, "wrong checkpoint")
    sources = [
        __file__,
        study.__file__,
        stock_family.__file__,
        camera.__file__,
        program.__file__,
        programs.__file__,
    ]
    if checkpoint:
        sources.extend([network.__file__, program_fit.__file__])
    binding = dict(
        seal=digest(panel / "seal.json"),
        source=[digest(Path(p)) for p in sources],
        weights=digest(checkpoint) if checkpoint else None,
        bank=[digest(p) for p in sorted((root / "train").glob("shard-*.npz"))],
    )
    path = out / "binding.json"
    if path.exists():
        require(read_unique(path) == binding, "changed evaluation inputs")
    else:
        write(path, binding)
    selected = sorted(k for k in seal if checkpoint or not k.startswith("train-"))
    neighbors = [None] * len(selected) if checkpoint else retrieve(root, selected, seal)
    jobs = ((root, k, seal[k], arm, n) for k, n in zip(selected, neighbors, strict=True))
    rows = []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(checkpoint,)) as pool:
        for i, row in enumerate(pool.map(evaluate, jobs, buffersize=workers * 5), 1):
            rows.append(row)
            if i % 100 == 0:
                print(i, flush=True)
    require(
        len(rows) == len(selected) == len({r["camera"] for r in rows}),
        "missing or repeated capture",
    )
    write(out / "summary.json", summarize(rows))


def report(root):
    names = ["base", *map(str, SEEDS)]
    bindings = [read_unique(root / k / "binding.json") for k in names]
    require(
        all(b["seal"] == bindings[0]["seal"] and b["bank"] == bindings[0]["bank"] for b in bindings)
        and all(b["source"] == bindings[1]["source"] for b in bindings[1:]),
        "unpaired results",
    )
    base, *models = [read_unique(root / k / "summary.json") for k in names]
    lines = [
        "## Training diagnostics",
        "",
        "Percent of 2,000 designs per row. Each column requires the entire corresponding field or multiset. Empty sets count when correct. Stock includes polygon order. Edge includes face. Pattern includes count. Draft and yaw measure presence. Kind and face are separate marginals. Structural match also requires correct associations and through flags. Exact additionally requires a valid solid.",
        "",
        "| Seed | Sample | Stock | Draft | Edge | Cut count | Kind | Face | Pattern | Yaw | Structural | Exact |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, model in zip(SEEDS, models, strict=True):
        for key in ("train-128", "fresh-128"):
            row = model[key]
            cols = "stock draft edge count kind face pattern yaw structural e_exact".split()
            lines.append(
                f"| {seed} | {key} | "
                + " | ".join(f"{100 * row[k] / row['n']:.2f}" for k in cols)
                + " |"
            )

    def triple(key, field):
        return "/".join(str(m[key][field]) for m in models)

    lines.extend(
        [
            "",
            "## Paired comparisons",
            "",
            "Counts in each cell give executable, exact and complete in that order. Slashes separate seeds 5601, 5602 and 5603. Rung d always uses the paired native 64 acquisition. Rungs e and f measure drafts before refusal. The next table counts returned successes against all attempts. Only complete candidates need STEP reopen here.",
            "",
        ]
    )
    for group in (
        ["fresh-128", "held-128", "audit-128"],
        ["fresh-64", "held-64", "audit-64"],
        ["anchor10-64", "mixed10-64"],
    ):
        lines.extend(
            [
                "| Rung | " + " | ".join(f"{k} ({base[k]['n']})" for k in group) + " |",
                "|---|" + "---|" * len(group),
            ]
        )
        for arm, title in zip(
            "abcdef",
            (
                "constant",
                "bounding box",
                "retrieval",
                "revised rules",
                "raw network",
                "after solver",
            ),
            strict=True,
        ):
            cells = []
            for key in group:
                cols = [arm + "_" + metric for metric in ("executable", "exact", "complete")]
                cells.append(
                    ", ".join(triple(key, c) if arm in "ef" else str(base[key][c]) for c in cols)
                )
            lines.append(f"| {arm} · {title} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(
        [
            "## Fit and refusal by family",
            "",
            "Changed counts accepted numerical updates. Lost and gained count individual changes in complete status before refusal. Returned columns require verifier acceptance. Each row uses the full denominator shown. The same designs recur across resolutions, methods and seeds.",
            "",
            "| Panel | N | Raw exact | Raw complete | Changed | Lost | Gained | Fitted complete | Accepted | Returned exact | Returned complete |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key in sorted(base):
        cols = "e_exact e_complete changed lost gained f_complete accepted returned_exact returned".split()
        lines.append(
            f"| {key} | {base[key]['n']} | " + " | ".join(triple(key, c) for c in cols) + " |"
        )
    lines.extend(["", "## Mechanical gate checks", ""])
    for seed, model in zip(SEEDS, models, strict=True):
        result = gates(base, model)
        status = ", ".join(k.upper() + (" passed" if result[k] else " failed") for k in "abcde")
        lost = ", ".join(result["declines"]) or "none"
        lines.append(
            f"* {seed} — {status}. Fitted declines occurred in {lost}. Underfit stop triggered = {result['underfit']}. Training lead above ten points = {result['gap_over_ten_points']}."
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=["prepare", "verify", "base", *map(str, SEEDS), "report"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--previous-panel",
        type=Path,
        help="also compare the historical camera bytes at verification",
    )
    args = parser.parse_args()
    os.umask(0o077)
    folder(args.root)
    if args.previous_panel:
        require(args.arm == "verify", "historical check belongs to verify")
        print("Historical captures matched", compare_legacy(args.root, args.previous_panel))
    if args.arm == "prepare":
        prepare(args.root, args.workers)
    else:
        run(args.root, args.arm, args.workers)


if __name__ == "__main__":
    main()
