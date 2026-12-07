"""Paired learned refusal checks. No evaluation label reaches prediction, fit or verification."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np

from formacad.data import camera, private_io, programs
from formacad.eval import mixed_review
from formacad.kernel import program
from formacad.kernel.axial_program import bounds, require
from formacad.solvers import program_fit
from scripts import check_stock

R4 = (
    "top fillet 1.5",
    "top chamfer 1.5",
    "bottom fillet 2",
    "draft 1",
    "vertical radius 3",
    "recess 0.3",
    "yaw 1",
    "offset 1",
    "pedestal upper taper",
    "pedestal chamfer 2",
    "side hole 2.5",
    "ball bottom",
    "double counterbore",
    "shaft flat 1.5",
    "corner notch",
    "yaw 3",
    "grooved pedestal",
)
GROUPS = (check_stock.FIRST, check_stock.SECOND, R4)
KINDS = sum(GROUPS, ())
SEEDS = (5601, 5602, 5603)
LEVELS = (10, 30)
COUNT = 32
# These source operations have no matching typed instruction. This is an
# editable-intent criterion. Equivalent geometry from other cuts is possible.
UNSUPPORTED = {
    "vertical fillets",
    "drill point",
    "three tiers",
    "step fillet",
    "crown",
    "tilted top",
    "ellipse",
    "boss",
    "obround",
    "tapered bore",
    "eccentric pedestal",
    "square tier",
    "vertical radius 3",
    "pedestal upper taper",
    "ball bottom",
}


def dimensions(seed):
    rng = np.random.default_rng(seed)
    width, length, height = rng.uniform([64, 54, 29], [88, 72, 44]).tolist()
    return width, length, height, float(rng.uniform(7, 11)), rng.uniform(-20, 20, 3).tolist(), rng


def new_control(kind, index):
    """Independent evaluation solids reconstructed from the brief's R4 descriptions."""
    seed = 5680000 + R4.index(kind) * 100 + index
    w, length, h, b, origin, _ = dimensions(seed)
    top = h / 2

    def disk(r, z, depth, x=0):
        return cq.Workplane("XY", origin=(x, 0, z)).circle(r).extrude(depth)

    def block(x, y, z, a, b, c):
        return cq.Workplane("XY", origin=(x, y, z)).rect(a, b).extrude(c)

    box = cq.Workplane("XY").box(w, length, h)
    cutter = disk(b, -top - 1, h + 2)
    if kind == "top fillet 1.5":
        stock = box.edges(">Z").fillet(1.5)
    elif kind == "top chamfer 1.5":
        stock = box.edges(">Z").chamfer(1.5)
    elif kind == "bottom fillet 2":
        stock = box.edges("<Z").fillet(2)
    elif kind == "draft 1":
        stock = cq.Workplane("XY", origin=(0, 0, -top)).rect(w, length).extrude(h, taper=1)
    elif kind == "vertical radius 3":
        stock = box.edges("|Z").fillet(3)
    elif kind == "recess 0.3":
        stock = box.cut(block(21, 0, top - 0.3, 8, 8, 1))
    elif kind.startswith("yaw "):
        stock = box.rotate((0, 0, 0), (0, 0, 1), float(kind.split()[-1]))
    elif kind == "offset 1":
        stock, cutter = box, disk(b, -top - 1, h + 2, 1)
    elif "pedestal" in kind:
        lower = disk(w / 2, -top, top)
        upper = disk(w / 4, 0, top)
        if kind == "pedestal upper taper":
            upper = cq.Workplane("XY").circle(w / 4).extrude(top, taper=3)
        stock, cutter = lower.union(upper), None
        if kind == "pedestal chamfer 2":
            stock = stock.edges(">Z").chamfer(2)
        elif kind == "grooved pedestal":
            stock = stock.cut(block(0, 0, top - 3, w, 4, 4))
    elif kind == "side hole 2.5":
        stock = box.cut(cq.Workplane("YZ", origin=(-w / 2 - 1, 18, 0)).circle(1.25).extrude(w + 2))
    elif kind == "ball bottom":
        stock = box.cut(cq.Solid.makeSphere(b, (0, 0, 0), angleDegrees1=-90))
        cutter = disk(b, 0, top + 1)
    elif kind == "double counterbore":
        stock = box.cut(disk(b + 4, top - 8, 9)).cut(disk(b + 8, top - 4, 5))
    elif kind == "shaft flat 1.5":
        stock = disk(w / 2, -top, h).cut(block(w / 2, 0, -top - 1, 3, w, h + 2))
    elif kind == "corner notch":
        stock = box.cut(block(w / 2, length / 2, -top - 1, 12, 12, h + 2))
    else:
        raise ValueError("unknown control")
    if cutter is not None:
        stock = stock.cut(cutter)
    shape = stock.val().translate(tuple(origin))
    require(shape.isValid() and len(shape.Solids()) == 1, "invalid control")
    return shape, seed


def reference(kind, seed):
    """Canonical editable source for controls expressible in the new grammar."""
    if kind in UNSUPPORTED:
        return None
    w, length, h, b, origin, rng = dimensions(seed)
    box = ["box", w, length, h]
    cyl = ["cylinder", w, h]
    tier = ["revolve", w, h, w / 2, h / 2]
    hole = ["through", "top", 0, 0, 2 * b]
    edge = {
        "top chamfer": ["chamfer", "top", 3],
        "top fillet": ["fillet", "top", 3],
        "bottom chamfer": ["chamfer", "bottom", 3],
        "top fillet 1.5": ["fillet", "top", 1.5],
        "top chamfer 1.5": ["chamfer", "top", 1.5],
        "bottom fillet 2": ["fillet", "bottom", 2],
        "draft": ["draft", 2],
        "draft 1": ["draft", 1],
    }
    if kind in edge:
        code = [box, edge[kind], hole]
    elif kind.startswith("yaw "):
        code = [box, hole, ["yaw", float(kind.split()[-1])]]
    elif kind in ("offset 1", "offset bore"):
        code = [box, ["through", "top", 1 if kind == "offset 1" else 3, 0, 2 * b]]
    elif kind in ("hexagon", "octagon"):
        code = [["polygon", 6 if kind == "hexagon" else 8, w, h], hole]
    elif kind == "tapered cylinder":
        code = [cyl, ["draft", 3], hole]
    elif kind == "underside pocket":
        code = [box, hole, ["pocket", "bottom", 21, 0, 11, 13, 9]]
    elif kind == "square pocket":
        code = [box, ["pocket", "top", 0, 0, 2 * b, 2 * b, 10]]
    elif kind == "keyway":
        code = [cyl, hole, ["pocket", "top", b, 0, 10, 5, h]]
    elif kind in ("cross hole 6", "side hole 4", "side hole 2.5"):
        code = [box, hole, ["through", "left", 18, 0, float(kind.split()[-1])]]
    elif kind in ("countersink", "mouth chamfer"):
        delta = 6 if kind == "countersink" else 2
        code = [box, ["countersink", "top", 0, 0, 2 * b, 0, 2 * (b + delta), delta]]
    elif kind in ("chamfered pedestal", "pedestal chamfer 2"):
        code = [tier, ["chamfer", "top", 3 if kind == "chamfered pedestal" else 2]]
    elif kind in ("flat shaft", "shaft flat 1.5"):
        code = [cyl, hole, ["pocket", "top", w / 2, 0, 12 if kind == "flat shaft" else 3, w, h]]
    elif kind == "side step":
        code = [box, hole, ["pocket", "top", w / 2, 0, 14, length + 2, h / 2]]
    elif kind in ("shallow recess", "recess 0.3"):
        code = [box, hole, ["pocket", "top", 21, 0, 8, 8, 0.6 if kind == "shallow recess" else 0.3]]
    elif kind == "rear counterbore":
        code = [
            box,
            ["counterbore", "bottom", 0, 0, 2 * b, 0, 2 * (b + 6), float(rng.uniform(5, 14))],
        ]
    elif kind == "groove":
        code = [box, hole, ["pocket", "top", 0, 19, w + 2, 5, 4]]
    elif kind == "split ring":
        code = [cyl, hole, ["pocket", "top", w / 4, 0, w / 2 + 1, 4, h]]
    elif kind == "pedestal bore":
        code = [tier, ["through", "top", 0, 0, 4]]
    elif kind == "double counterbore":
        code = [
            box,
            ["counterbore", "top", 0, 0, 2 * b, 0, 2 * b + 8, 8],
            ["blind", "top", 0, 0, 2 * b + 16, 4],
        ]
    elif kind == "corner notch":
        code = [box, hole, ["pocket", "top", w / 2, length / 2, 12, 12, h]]
    elif kind == "grooved pedestal":
        code = [tier, ["pocket", "top", 0, 0, w, 4, 3]]
    else:
        raise ValueError("missing control intent")
    return code + [["move", *origin]]


def create(kind, index):
    if kind in R4:
        shape, seed = new_control(kind, index)
    else:
        shape, _, seed = check_stock.sample(kind, index)
    target = reference(kind, seed)
    if target:
        rebuilt = program.build(target)
        require(
            np.allclose(bounds(shape), bounds(rebuilt), atol=1e-5)
            and np.isclose(shape.Volume(), rebuilt.Volume(), rtol=1e-6),
            "control source disagrees with reference",
        )
    tri = program.tessellate(shape)
    return target, [programs.capture(tri, seed + 10000, n / 100, resolution=128) for n in LEVELS]


def jobs(root, count):
    for k, kind in enumerate(KINDS):
        for i in range(count):
            yield root / f"{k:02d}-{i:02d}.npz", kind, i


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(job):
    path, kind, i = job
    if not path.exists():
        target, pair = create(kind, i)
        fields = {
            f"{n}_{key}": value
            for n, obs in zip(LEVELS, pair, strict=True)
            for key, value in obs.items()
        }
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as out:
            np.savez(out, target=json.dumps(target), **fields)
        tmp.replace(path)
    return digest(path)


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def bind(path, value):
    if not path.exists():
        write(path, value)
    require(private_io.read_unique(path) == value, "changed control experiment")


def start(weights):
    private_io.disable_crash_dumps()
    import torch
    from formacad.models import program as network

    global MODEL
    torch.set_num_threads(1)
    MODEL = network.load(weights)


def evaluate(job):
    from formacad.eval import programs as study
    from formacad.models import program as network

    path, kind, _, out, expected = job
    require(digest(path) == expected, "changed control panel")
    if out.exists():
        return private_io.read_unique(out)
    rows = []
    with np.load(path, allow_pickle=False) as data:
        target = json.loads(str(data["target"]))
        require((target is None) == (kind in UNSUPPORTED), "changed control intent")
        for n in LEVELS:
            obs = {key: data[f"{n}_{key}"] for key in camera.CAMERA_FIELDS}
            row = dict(
                kind=kind, noise=n, camera=camera.camera_digest(obs), accepted=False, complete=False
            )
            try:
                raw = network.predict(MODEL, obs)
                final, info = program_fit.refine(raw, obs)
                row.update(accepted=info["accepted"], raw=raw, final=final, fit=info)
                if row["accepted"] and target is not None:
                    row["complete"] = study.score(target, final, None)["complete"]
            except Exception as exc:
                row["failure"] = type(exc).__name__
            rows.append(row)
    write(out, rows)
    return rows


def aggregate(rows, count):
    require(
        len(rows) == count * len(KINDS) * len(LEVELS)
        and len({r["camera"] for r in rows}) == len(rows),
        "missing or duplicate controls",
    )
    result = {}
    for kind in KINDS:
        result[kind] = {}
        for n in LEVELS:
            subset = [r for r in rows if r["kind"] == kind and r["noise"] == n]
            require(len(subset) == count, "wrong number of controls")
            accepted = sum(r["accepted"] for r in subset)
            complete = sum(r["complete"] for r in subset)
            wrong = accepted - complete
            result[kind][str(n)] = dict(
                attempted=count,
                accepted=accepted,
                complete=complete,
                failed=sum("failure" in r for r in subset),
                wrong=wrong,
                interval=mixed_review.interval(wrong, count),
            )
    return result


def report(summaries):
    print("### Learned refusal controls\n")
    print(
        "Each class uses 32 solids reconstructed from the audit descriptions. These are independent implementations. Each pair uses the same solid, pose, missing rays and standardized depth noise at 128 pixels per side. The two noise levels are 0.10 and 0.30 mm. Each arrow gives wrong acceptances out of 32 at 0.10 → 0.30 mm. The interval key below applies to every count and gives two-sided 95% Wilson intervals in percent, without adjustment for multiple comparisons. Seeds reuse the same parts. Failures and refusals remain in the denominator.\n"
    )
    print(
        "Outside marks a source operation outside the typed vocabulary. Any return fails that editable-intent check, even if a different construction could approximate the solid. For the other controls a return counts as wrong unless it matches the canonical typed reference within the standard tolerances and reopens from STEP. The reference's volume and bounds are checked against the independent solid. Some references admit equivalent parameterizations. The historical stock rules had narrower scope.\n"
    )
    intervals = {}
    print("| Panel | Source feature | Intent | 5601 | 5602 | 5603 |")
    print("|---|---|---|---|---|---|")
    for group, kinds in enumerate(GROUPS, 2):
        for kind in kinds:
            cells = []
            for summary in summaries:
                results = []
                for level in LEVELS:
                    item = summary[kind][str(level)]
                    intervals[item["wrong"]] = item["interval"]
                    results.append(str(item["wrong"]))
                cells.append(" → ".join(results))
            intent = "Outside" if kind in UNSUPPORTED else "Typed"
            print(f"| R{group} | {kind.capitalize()} | {intent} | " + " | ".join(cells) + " |")
    print("\n**95% Wilson interval for each count above**\n")
    for wrong, (low, high) in sorted(intervals.items()):
        print(f"- {wrong}/32 gives [{100 * low:.1f}%, {100 * high:.1f}%]")
    print()
    for name, kinds in (
        ("Unsupported intent", UNSUPPORTED),
        ("Typed references", set(KINDS) - UNSUPPORTED),
    ):
        print(f"**{name}** ({COUNT * len(kinds)} attempts per level and seed)\n")
        for seed, summary in zip(SEEDS, summaries, strict=True):
            cells = []
            for level in LEVELS:
                items = [summary[kind][str(level)] for kind in kinds]
                cells.append(
                    ", ".join(
                        f"{sum(item[field] for item in items)} {field}"
                        for field in ("accepted", "wrong", "failed")
                    )
                )
            print(f"- {seed} — " + " → ".join(cells))
        print()
    print(
        "Failed counts exceptions during prediction, execution or scoring. A local refusal can also follow an incomplete render check. No accepted draft is approved."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["prepare", "report", *map(str, SEEDS)])
    parser.add_argument("--models", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    if not root.exists():
        private_io.private_output(root)
    require(
        not any((parent / ".git").exists() for parent in (root, *root.parents)),
        "private output required",
    )
    panel = root / "panel"
    plan = list(jobs(panel, COUNT))
    if args.action == "prepare":
        if not panel.exists():
            private_io.private_output(panel)
        with ProcessPoolExecutor(args.workers) as pool:
            signatures = list(pool.map(prepare, plan, chunksize=4))
        bind(root / "seal.json", signatures)
        print(f"Prepared {len(plan)} paired controls")
        return
    signatures = private_io.read_unique(root / "seal.json")
    require(len(signatures) == len(plan), "incomplete control panel")
    if args.action == "report":
        require([digest(job[0]) for job in plan] == signatures, "changed control panel")
        summaries = []
        cameras = None
        sources = None
        for seed in SEEDS:
            folder = root / str(seed)
            rows = [
                r
                for path, _, _ in plan
                for r in private_io.read_unique(folder / (path.stem + ".json"))
            ]
            binding = private_io.read_unique(folder / "binding.json")
            require(binding["panel"] == digest(root / "seal.json"), "wrong panel binding")
            if cameras is None:
                cameras = [r["camera"] for r in rows]
                sources = binding["source"]
            require(
                cameras == [r["camera"] for r in rows] and sources == binding["source"],
                "unpaired control runs",
            )
            summary = aggregate(rows, COUNT)
            require(
                summary == private_io.read_unique(folder / "summary.json"), "changed control totals"
            )
            summaries.append(summary)
        report(summaries)
        return
    from formacad.models import program as network

    folder = root / args.action
    if not folder.exists():
        private_io.private_output(folder)
    weights = args.models / f"{args.action}.pt"
    bind(
        folder / "binding.json",
        dict(
            weights=digest(weights),
            panel=digest(root / "seal.json"),
            source=[
                digest(Path(module))
                for module in (
                    __file__,
                    program_fit.__file__,
                    program_fit.stock_family.__file__,
                    network.__file__,
                    program.__file__,
                )
            ],
        ),
    )
    tasks = [
        (*job, folder / (job[0].stem + ".json"), signature)
        for job, signature in zip(plan, signatures, strict=True)
    ]
    with ProcessPoolExecutor(args.workers, initializer=start, initargs=(weights,)) as pool:
        rows = [r for pair in pool.map(evaluate, tasks, chunksize=2) for r in pair]
    bind(folder / "summary.json", aggregate(rows, COUNT))
    print(f"Scored {len(rows)} captures")


if __name__ == "__main__":
    main()
