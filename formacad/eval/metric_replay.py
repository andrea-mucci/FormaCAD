"""Exercise generated STEP and confirmed edits on a fixed prefix of synthetic test cases."""

import formacad.solvers.channel_repair as channel_repair_module
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
import os
from pathlib import Path

import numpy as np
import torch

import formacad.inspect.apertures as apertures_module
import formacad.data.intent_examples as intent_examples_module
import formacad.models.channel_edits as channel_edits_module
import formacad.data.sources as sources_module
import formacad.data.fluted as fluted_module
import formacad.solvers.revision as revision_module
import formacad.kernel.sections as sections_module
import formacad.models.late_fusion as late_fusion_module
import formacad.models.metric_encoder as metric_encoder_module
import formacad.data.metric_examples as metric_examples_module
from formacad.eval.occupancy_benchmark import digest
from formacad.data.mesh_io import check


def capture(index, path):
    recipe = fluted_module.design(index)
    meta, arrays = fluted_module.sample(recipe)
    arrays.pop("triangles_mm")
    noisy = intent_examples_module.degraded(arrays, np.random.default_rng([38, index]))
    keep = ("points_mm", "normals", "center_mm", "depth_mm", "mask", "pitch_mm")
    with path.open("xb") as f:
        np.savez_compressed(f, **{k: noisy[k] for k in keep})
    return recipe, meta["normalized_sha256"]


def trial(generate, weights, source, truth, folder):
    # Always request a change. This is simulated confirmation on generated fixtures only.
    close = truth["through"] == truth["channels"]
    target = 0 if close else truth["channels"]
    request = channel_edits_module.SHIFT[int(close)]
    draft = folder / "draft"
    proposal = generate(weights, source, request, draft, step=True)
    shape = channel_repair_module.reopen(draft / "part.step")
    state = proposal["recipe"]["channels"] == truth["channels"] and (
        proposal["recipe"]["through"] == sections_module.genus(shape) == truth["through"]
    )
    views = apertures_module.review(source, draft / "part.step")
    row = dict(state=state, aligned=not views["conflicting_views"], status="ask")
    if proposal["status"] == "proposal":
        result = revision_module.revise(
            draft, folder / "edited", proposal["proposed_through"], step=True
        )
        count = result["step"]["through"]
        row.update(
            status="correct" if state and count == target else "wrong", through=count, target=target
        )
    return row


def case(job):
    i, item, models, output = job
    torch.set_num_threads(1)
    check(item["index"] == metric_examples_module.START["test"] + i, "wrong test order")
    folder = output / f"case-{i:03}"
    folder.mkdir()
    source = folder / "capture.npz"
    truth, key = capture(item["index"], source)
    check(key == item["key"], "wrong shape")
    row = {}
    for k, path in models.items():
        generate = late_fusion_module.generate if k == "parent" else metric_encoder_module.generate
        try:
            row[k] = trial(generate, path, source, truth, folder / k)
        except (ValueError, RuntimeError) as exc:
            row[k] = dict(status="failed", reason=str(exc))
    sources_module.write(folder / "score.json", row)
    print(i, row, flush=True)
    return row


def run(dataset, parent, compact, large, output, count, workers=1, wide=None):
    check(1 <= workers <= 8, "choose one to eight workers")
    manifest = dataset / "manifest.json"
    identity = digest(manifest)
    rows = json.loads(manifest.read_text())["test"]
    check(1 <= count <= len(rows), "choose a nonempty test prefix")
    if wide is None:
        check(compact is not None and large is not None, "supply both matched models")
        models = dict(parent=parent, compact=compact, large=large)
    else:
        check(compact is None and large is None, "wide replay runs separately")
        meta = torch.load(wide, map_location="cpu", weights_only=True)
        check(
            meta["size"] in metric_encoder_module.WIDTHS
            and meta["size"].startswith("wide")
            and meta["hashes"]["parent"] == digest(parent),
            "wrong wider model",
        )
        models = {meta["size"]: wide}
    hashes = {k: digest(p) for k, p in models.items()}
    check(len(set(hashes.values())) == len(models), "duplicate weights")
    lineage = []
    for k in () if wide else ("compact", "large"):
        meta = torch.load(models[k], map_location="cpu", weights_only=True)
        check(
            meta["size"] == k and meta["hashes"]["parent"] == hashes["parent"],
            "wrong size or parent",
        )
        lineage.append((meta["hashes"], meta["seed"], meta["steps"]))
    check(not lineage or lineage[0] == lineage[1], "unpaired training runs")
    output.mkdir(parents=True, mode=0o700)
    jobs = [(i, item, models, output) for i, item in enumerate(rows[:count])]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(case, jobs))
    check(hashes == {k: digest(p) for k, p in models.items()}, "changed weights")
    check(digest(manifest) == identity, "changed test manifest")
    summary = {}
    for k in models:
        values = [r[k] for r in results]
        summary[k] = dict(
            attempts=count,
            **{
                s: sum(v["status"] == s for v in values)
                for s in ("correct", "wrong", "ask", "failed")
            },
            aligned_correct=sum(v["status"] == "correct" and v["aligned"] for v in values),
        )
    sources_module.write(
        output / "summary.json",
        dict(
            private=True,
            weights=hashes,
            manifest=identity,
            summary=summary,
        ),
    )
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("compact", "large", "wide"):
        p.add_argument("--" + k, type=Path)
    for k in ("dataset", "parent", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--workers", type=int, default=1)
    print(run(**vars(p.parse_args())))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "aperture39": "apertures_module",
        "joint37_data": "intent_examples_module",
        "multi29": "channel_edits_module",
        "organic16": "sources_module",
        "organic28": "fluted_module",
        "revise38": "revision_module",
        "sections23": "sections_module",
        "shared39": "late_fusion_module",
        "shared40": "metric_encoder_module",
        "shared40_data": "metric_examples_module",
    },
)
