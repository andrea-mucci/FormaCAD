"""Frozen mixed camera-to-edit confirmation. Only aggregate results leave private storage."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cadquery as cq
import numpy as np

from formacad.data import camera, compound_examples, opposing
from formacad.data.private_io import private_output, read_unique, study_results
from formacad.eval.bench_v1.families import turned
from formacad.inspect import reconstruct
from formacad.kernel import axial_program, compound_stock, pedestal
from formacad.kernel.axial_program import require

GROUPS = ("single", "compound", "pedestal", "unsupported")
COUNTS = (64, 64, 64, 32)


def example(group, index, stream):
    seed = stream + 1000 * GROUPS.index(group) + index
    rng = np.random.default_rng(seed)
    draw = rng.uniform
    center = draw(-30, 30, 3).tolist()
    if group == "single":
        width, length = draw(54, 98, 2).tolist()
        box = index % 4 < 2
        through = bool(index % 2)
        if not box:
            length = width
        height = draw(20, 55)
        target = dict(
            center=center,
            solid="box" if box else "cylinder",
            through=through,
            width=width,
            length=length,
            height=height,
            diameter=min(width, length) * draw(0.22, 0.50),
            depth=height if through else height * draw(0.30, 0.75),
        )
        shape = axial_program.build(target)
    elif group == "compound":
        target = compound_examples.draw(seed, index)
        shape = compound_stock.build(target)
    elif group == "pedestal":
        width = draw(60, 96)
        upper = width * draw(0.40, 0.68)
        height = draw(30, 64)
        lower = height * draw(0.25, 0.55)
        target = dict(
            schema=pedestal.SCHEMA,
            center=center,
            width=width,
            height=height,
            lower_height=lower,
            upper_diameter=upper,
        )
        profile = [
            (0, 0),
            (width / 2, 0),
            (width / 2, lower),
            (upper / 2, lower),
            (upper / 2, height),
            (0, height),
        ]
        shape = (
            cq.Workplane("XZ")
            .polyline(profile)
            .close()
            .revolve(360, (0, 0), (0, 1))
            .val()
            .translate((center[0], center[1], center[2] - height / 2))
        )
    else:
        target = None
        if index % 2:
            part = turned(
                draw(25, 42), draw(42, 80), draw(5, 10), bool(index % 4 == 1), draw(8, 15)
            )
        else:
            part = cq.Workplane("XY").box(*draw(35, 88, 3))
        shape = part.val().translate(tuple(center))
    require(shape.isValid() and len(shape.Solids()) == 1, "invalid reference")
    vertices, faces = shape.tessellate(0.012, 0.11)
    triangles = np.asarray([v.toTuple() for v in vertices])[np.asarray(faces)]
    both = opposing.capture_triangles(triangles, seed + 5000)[1]
    obs = {key: both[key] for key in camera.CAMERA_FIELDS}
    request = dict(
        field=("width", "height")[index // 4 % 2],
        delta_mm=(-1 if index // 8 % 2 else 1) * draw(0.25, 1.25),
    )
    return target, obs, request


def intended(program, request):
    field = request["field"]
    updated = {**program, field: program[field] + request["delta_mm"]}
    if program.get("solid") == "cylinder":
        updated["length"] = updated["width"]
    if program.get("through"):
        updated["depth"] = updated["height"]
    return updated


def dimensions(program):
    values = dict(zip(("cx", "cy", "cz"), program["center"], strict=True))
    values.update(width=program["width"], height=program["height"])
    if program.get("schema") == pedestal.SCHEMA:
        return ("pedestal",), dict(
            values, upper_diameter=program["upper_diameter"], lower_height=program["lower_height"]
        )
    values["length"] = program["length"]
    if "groups" not in program:
        return ("single", program["solid"], program["through"]), dict(
            values, diameter=program["diameter"], depth=program["depth"]
        )
    topology = ["compound", program["solid"]]
    for i, (x, y, _, radius, depth, through, step) in enumerate(
        sorted(compound_stock.cuts(program))
    ):
        topology.append((through, step is not None))
        fields = dict(dx=x - values["cx"], dy=y - values["cy"], diameter=2 * radius, depth=depth)
        if step:
            fields.update(shoulder_diameter=step["diameter"], shoulder_depth=step["depth"])
        values.update({f"{key}.{i}": v for key, v in fields.items()})
    return tuple(topology), values


def errors(target, actual):
    expected, truth = dimensions(target)
    observed, fit = dimensions(actual)
    if expected != observed:
        return None
    return {key: abs(value - fit[key]) for key, value in truth.items()}


def evaluate(job):
    group, index, stream = job
    target, obs, request = example(group, index, stream)
    row = dict(
        group=group,
        camera=camera.camera_digest(obs),
        proposed=False,
        topology=False,
        reopened=False,
        complete=False,
        errors={},
        edited_errors={},
    )
    try:
        proposal = reconstruct.preview(obs, request)
    except ValueError:
        return row
    row["preview_sha256"] = proposal["preview_sha256"]
    row["proposed"] = True
    if target is None:
        return row
    source, edited = proposal["source"], proposal["proposed"]
    before = errors(target, source)
    after = errors(intended(target, request), edited)
    row["topology"] = before is not None and after is not None
    row["errors"] = before or {}
    row["edited_errors"] = after or {}
    require(edited == intended(source, request), "wrong edit propagation")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "result"
        reply = dict(preview_sha256=proposal["preview_sha256"], export_for_review=True)
        root = Path(temp)
        np.savez(root / "camera.npz", **obs)
        (root / "request.json").write_text(json.dumps(request))
        (root / "reply.json").write_text(json.dumps(reply))
        try:
            reconstruct.run(root / "camera.npz", root / "request.json", path, root / "reply.json")
        except (ValueError, RuntimeError):
            return row
        for name in ("source", "proposed"):
            folder = path / "review" / name
            require(read_unique(folder / "program.json") == proposal[name], "changed saved program")
            require(
                read_unique(folder / "verification.json")["stage"] == "STEP round-trip",
                "missing reopen",
            )
    row["reopened"] = True
    row["complete"] = row["topology"] and max(*before.values(), *after.values()) <= 1
    return row


def interval(k, n):
    z = 1.95996398454
    mid = (k + z * z / 2) / (n + z * z)
    half = z * np.sqrt(k * (1 - k / n) + z * z / 4) / (n + z * z)
    return [max(0.0, mid - half), min(1.0, mid + half)]


def summarize(rows):
    require(len({r["camera"] for r in rows}) == len(rows), "duplicate capture")
    summary = {}
    for group, n in zip(GROUPS, COUNTS, strict=True):
        cases = [r for r in rows if r["group"] == group]
        require(len(cases) == n, "incomplete group")
        counts = {
            key: sum(r[key] for r in cases)
            for key in ("proposed", "topology", "reopened", "complete")
        }
        proposed, complete = counts["proposed"], counts["complete"]
        if group == "unsupported":
            summary[group] = dict(
                attempted=n, false_proposals=proposed, interval=interval(proposed, n)
            )
            continue
        metrics = {}
        for stage in ("errors", "edited_errors"):
            fields = defaultdict(list)
            for row in cases:
                for key, error in row[stage].items():
                    fields[key.split(".")[0]].append(error)
            metrics[stage] = {
                key: dict(n=len(v), mae_mm=float(np.mean(v))) for key, v in fields.items()
            }
        summary[group] = dict(
            attempted=n,
            **counts,
            interval=interval(complete, n),
            proposal_failure_rate=(1 - complete / proposed if proposed else None),
            **metrics,
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if not args.verify:
        private_output(args.output)
    jobs = [(group, i, 5300000) for group, n in zip(GROUPS, COUNTS, strict=True) for i in range(n)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(evaluate, jobs))
    summary = summarize(rows)
    study_results(args.output, rows, summary, verify=args.verify)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
