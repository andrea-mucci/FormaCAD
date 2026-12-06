"""Frozen synthetic transfer, edit controls and reopened CAD checks."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np
import torch

import formacad.models.edit_generator as edit_generator_module
import formacad.data.edit_examples as edit_examples_module
import formacad.kernel.loft as loft_module
import formacad.eval.loft_scores as loft_scores_module
from formacad.models.train_generator import MODES
from formacad.data.sources import write
from formacad.data.mesh_io import check


def edited(r, ratio, kind):
    floor = int(kind == "cavity")
    opening = (np.asarray(r["outer"])[floor:] * ratio).tolist()
    return dict(r, floor_index=floor, openings=[] if kind == "solid" else [opening])


def rule(x, present):
    # A cap visible around the central axis indicates a solid top or cup floor.
    occupied = x[present, :, -1].max(0) > 0
    return "solid" if occupied[-1] else "cavity" if occupied[1] else "through"


def benchmark(weights, out, count=60, native=False):
    check(6 <= count <= 300 and count % 3 == 0, "choose a balanced test size")
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    model = edit_generator_module.load(weights)
    rows = []
    metrics = defaultdict(list)
    for i in range(count):
        ref, ratio, harmonic, arrays = edit_examples_module.example(i, test=True)
        source = edit_generator_module.KINDS[i % 3]
        goal = (i % 3 + 1 + i // 3 % 2) % 3
        wrong = 3 - i % 3 - goal
        target = edited(
            ref, ratio if source != "solid" else 0.69, edit_generator_module.KINDS[goal]
        )
        for modes in MODES:
            name = "+".join(modes)
            x, present, frame = edit_generator_module.observe(arrays, modes)
            r, p = edit_generator_module.generate(model, arrays, modalities=modes)
            changed, edit = edit_generator_module.generate(
                model, arrays, edit_generator_module.PHRASES[goal][2], modes
            )
            _, mismatch = edit_generator_module.generate(
                model, arrays, edit_generator_module.PHRASES[wrong][2], modes
            )
            _, familiar = edit_generator_module.generate(
                model, arrays, edit_generator_module.PHRASES[goal][0], modes
            )
            baseline = rule(x, present)
            anchor = x[present, :, : edit_generator_module.N].mean(0).clip(0.12, 1.6)
            truth = edit_examples_module.radial_target(ref, frame)
            predicted = np.linalg.norm(r["outer"], axis=2) / frame["scale"]
            metrics[name].append(
                dict(
                    preserve_correct=int(p["operation"] == source),
                    rule_preserve_correct=int(baseline == source),
                    edit_correct=int(edit["operation"] == edit_generator_module.KINDS[goal]),
                    familiar_edit_correct=int(
                        familiar["operation"] == edit_generator_module.KINDS[goal]
                    ),
                    no_words_match_edit=int(p["operation"] == edit_generator_module.KINDS[goal]),
                    wrong_words_match_edit=int(
                        mismatch["operation"] == edit_generator_module.KINDS[goal]
                    ),
                    follows_wrong_words=int(
                        mismatch["operation"] == edit_generator_module.KINDS[wrong]
                    ),
                    radial_mae_mm=float(np.mean(np.abs(predicted - truth)) * frame["scale"]),
                    anchor_mae_mm=float(np.mean(np.abs(anchor - truth)) * frame["scale"]),
                )
            )
            if len(modes) == 1:
                continue
            base = edit_generator_module.recipe(frame, baseline, anchor, 0.69)
            base_edit = edit_generator_module.recipe(
                frame, edit_generator_module.KINDS[goal], anchor, 0.69
            )
            row = dict(
                index=i,
                harmonic=harmonic,
                source=source,
                target=edit_generator_module.KINDS[goal],
                predicted=p["operation"],
                edited=edit["operation"],
            )
            for name, truth, pred, prior, report in [
                ("preserve", ref, r, base, p),
                ("edit", target, changed, base_edit, edit),
            ]:
                tri = loft_scores_module.source_frame(edit_examples_module.mesh(truth), pred)
                candidates = {
                    "generated": edit_examples_module.mesh(pred),
                    "rule": edit_examples_module.mesh(prior),
                }
                if i < 6:
                    folder = out / f"case-{i}" / name
                    checks = loft_module.export(pred, folder, native and name == "edit" and i < 3)
                    write(folder / "prediction.json", report)
                    shape = cq.importers.importStep(str(folder / "part.step")).val()
                    candidates["reopened"] = loft_scores_module.triangles(shape)
                    row[name + "_step"] = checks["step_reopened"]
                    row[name + "_native_edits"] = len(checks.get("native", []))
                row[name] = {
                    k: v["iou"] for k, v in loft_scores_module.compare(tri, candidates, 64).items()
                }
            if i < 6:
                np.savez_compressed(out / f"case-{i}" / "input.npz", **arrays)
            rows.append(row)
    summary = {
        name: {
            k: (
                float(np.mean([v[k] for v in values]))
                if k.endswith("_mm")
                else sum(v[k] for v in values)
            )
            for k in values[0]
        }
        for name, values in metrics.items()
    }
    overlap = {
        name: {
            method: float(np.median([r[name][method] for r in rows if method in r[name]]))
            for method in rows[0][name]
        }
        for name in ("preserve", "edit")
    }
    result = dict(
        sources=count,
        test_harmonics=[3, 5],
        operations_and_mean_errors=summary,
        median_material_iou=overlap,
        reopened_steps=sum(r.get(k + "_step", False) for r in rows for k in ["edit", "preserve"]),
        native_states=sum(r.get("edit_native_edits", 0) for r in rows),
        scope="Synthetic held-out harmonic families and phrase combinations. Every requested edit changes topology. Wrong words specify the third operation. Generated and rule IoU use triangulated recipes on 64 squared scanlines. Reopened STEP IoU covers the first six sources per task. Native states cover initial and taller edits of the first three changed outputs when enabled.",
    )
    write(out / "rows.json", rows)
    write(out / "summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=60)
    p.add_argument("--native", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    print(json.dumps(benchmark(args.weights, args.output, args.count, args.native), indent=2))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "g": "edit_generator_module",
        "data": "edit_examples_module",
        "loft19": "loft_module",
        "score": "loft_scores_module",
    },
)
