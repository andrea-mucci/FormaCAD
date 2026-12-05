"""Frozen synthetic transfer, edit controls and reopened CAD checks."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np
import torch

from . import generate20 as g, generate20_data as data, loft19, loft19_eval as score
from .generate20_train import MODES
from .organic16 import write
from .organic16_mesh import check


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
    model = g.load(weights)
    rows = []
    metrics = defaultdict(list)
    for i in range(count):
        ref, ratio, harmonic, arrays = data.example(i, test=True)
        source = g.KINDS[i % 3]
        goal = (i % 3 + 1 + i // 3 % 2) % 3
        wrong = 3 - i % 3 - goal
        target = edited(ref, ratio if source != "solid" else 0.69, g.KINDS[goal])
        for modes in MODES:
            name = "+".join(modes)
            x, present, frame = g.observe(arrays, modes)
            r, p = g.generate(model, arrays, modalities=modes)
            changed, edit = g.generate(model, arrays, g.PHRASES[goal][2], modes)
            _, mismatch = g.generate(model, arrays, g.PHRASES[wrong][2], modes)
            _, familiar = g.generate(model, arrays, g.PHRASES[goal][0], modes)
            baseline = rule(x, present)
            anchor = x[present, :, : g.N].mean(0).clip(0.12, 1.6)
            truth = data.radial_target(ref, frame)
            predicted = np.linalg.norm(r["outer"], axis=2) / frame["scale"]
            metrics[name].append(
                dict(
                    preserve_correct=int(p["operation"] == source),
                    rule_preserve_correct=int(baseline == source),
                    edit_correct=int(edit["operation"] == g.KINDS[goal]),
                    familiar_edit_correct=int(familiar["operation"] == g.KINDS[goal]),
                    no_words_match_edit=int(p["operation"] == g.KINDS[goal]),
                    wrong_words_match_edit=int(mismatch["operation"] == g.KINDS[goal]),
                    follows_wrong_words=int(mismatch["operation"] == g.KINDS[wrong]),
                    radial_mae_mm=float(np.mean(np.abs(predicted - truth)) * frame["scale"]),
                    anchor_mae_mm=float(np.mean(np.abs(anchor - truth)) * frame["scale"]),
                )
            )
            if len(modes) == 1:
                continue
            base = g.recipe(frame, baseline, anchor, 0.69)
            base_edit = g.recipe(frame, g.KINDS[goal], anchor, 0.69)
            row = dict(
                index=i,
                harmonic=harmonic,
                source=source,
                target=g.KINDS[goal],
                predicted=p["operation"],
                edited=edit["operation"],
            )
            for name, truth, pred, prior, report in [
                ("preserve", ref, r, base, p),
                ("edit", target, changed, base_edit, edit),
            ]:
                tri = score.source_frame(data.mesh(truth), pred)
                candidates = {"generated": data.mesh(pred), "rule": data.mesh(prior)}
                if i < 6:
                    folder = out / f"case-{i}" / name
                    checks = loft19.export(pred, folder, native and name == "edit" and i < 3)
                    write(folder / "prediction.json", report)
                    shape = cq.importers.importStep(str(folder / "part.step")).val()
                    candidates["reopened"] = score.triangles(shape)
                    row[name + "_step"] = checks["step_reopened"]
                    row[name + "_native_edits"] = len(checks.get("native", []))
                row[name] = {k: v["iou"] for k, v in score.compare(tri, candidates, 64).items()}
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
