"""Measure selected dimensions on registered fluted STEP solids in millimetres."""

import argparse
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from OCP.BRepBndLib import BRepBndLib
from OCP.Bnd import Bnd_Box
from scipy.optimize import linear_sum_assignment

import formacad.kernel.channel_step as channel_step_module
import formacad.data.fluted as fluted_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.sections as sections_module
from formacad.eval.occupancy_benchmark import digest
from formacad.data.mesh_io import check

BANDS = (0.01, 0.1, 0.5)
GROUPS = ("top", "bottom", "floors")


def bounds(shape):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    b = np.array(box.Get()).reshape(2, 3)
    check(np.isfinite(b).all() and (b[1] >= b[0]).all(), "invalid bounds")
    return b


def feature(wire):
    lo, hi = bounds(wire)
    return [*((lo + hi) / 2).tolist(), *(hi - lo)[:2].tolist()]


def measure(shape):
    """Global XYZ limits and horizontal opening/floor centers and XY spans."""
    check(shape.isValid() and shape.Volume() > 0, "invalid solid")
    genus = sections_module.genus(shape)
    box = bounds(shape)
    caps = {}
    floors = []
    for face in shape.Faces():
        if face.geomType() != "PLANE":
            continue
        lo, hi = bounds(face)
        check(hi[2] - lo[2] < 1e-5, "expected horizontal faces only")
        z = (lo[2] + hi[2]) / 2
        side = next(
            (k for k, h in zip(("bottom", "top"), box[:, 2], strict=True) if abs(z - h) < 1e-5),
            None,
        )
        if side:
            check(side not in caps, "split cap")
            caps[side] = [feature(w) for w in face.innerWires()]
        else:
            check(not face.innerWires(), "unexpected floor with holes")
            floors.append(feature(face.outerWire()))
    check(
        set(caps) == {"bottom", "top"}
        and len(caps["bottom"]) == genus
        and len(caps["top"]) == genus + len(floors)
        and caps["top"],
        "unsupported fluted feature layout",
    )
    return dict(
        bounds=box.tolist(), spans=(box[1] - box[0]).tolist(), genus=genus, floors=floors, **caps
    )


def compare(reference, actual):
    """Use minimum total center distance within each feature class, without realignment."""
    delta = {k: (np.asarray(actual[k]) - reference[k]).tolist() for k in ("bounds", "spans")}
    largest = max(float(np.abs(v).max()) for v in delta.values())
    complete = reference["genus"] == actual["genus"]
    for group in GROUPS:
        a, b = [np.asarray(item[group]).reshape(-1, 5) for item in (reference, actual)]
        i, j = linear_sum_assignment(np.linalg.norm(a[:, None, :3] - b[None, :, :3], axis=2))
        diff = b[j] - a[i]
        delta[group] = dict(
            reference=i.tolist(),
            actual=j.tolist(),
            errors_mm=diff.tolist(),
            missing=len(a) - len(i),
            extra=len(b) - len(j),
        )
        complete &= len(a) == len(b)
        largest = max(largest, float(np.abs(diff).max(initial=0)))
    check(np.isfinite(largest), "nonfinite dimension")
    return dict(same_layout=complete, signed_delta=delta, largest_matched_error_mm=largest)


def passes(result, tolerance):
    check(
        type(tolerance) in (int, float) and np.isfinite(tolerance) and tolerance > 0,
        "expected positive tolerance in mm",
    )
    return result["same_layout"] and result["largest_matched_error_mm"] <= tolerance


def local_errors(rows, group):
    matches = [row["signed_delta"][group] for row in rows]
    errors = [v for match in matches for v in match["errors_mm"]]
    return dict(
        matched=len(errors),
        missing=sum(m["missing"] for m in matches),
        extra=sum(m["extra"] for m in matches),
        mean_absolute_error_mm=np.abs(errors).mean(0).tolist() if errors else None,
    )


def totals(records, bands):
    rows = [r for r in records if r is not None]
    spans = np.array([r["signed_delta"]["spans"] for r in rows])
    complete = [r["largest_matched_error_mm"] for r in rows if r["same_layout"]]
    return dict(
        attempts=len(records),
        measured=len(rows),
        same_layout=len(complete),
        mean_absolute_span_error_mm=np.abs(spans).mean(0).tolist() if rows else None,
        local={g: local_errors(rows, g) for g in GROUPS},
        spans_passed={str(t): int((np.abs(spans) <= t).all(1).sum()) if rows else 0 for t in bands},
        worst_complete_error_mm=max(complete, default=None),
        passed={str(t): sum(passes(r, t) for r in rows) for t in bands},
    )


def audit(reference, candidate, bands):
    paths = [reference, candidate]
    before = [digest(p) for p in paths]
    a, b = [measure(channel_repair_module.reopen(p)) for p in paths]
    check(before == [digest(p) for p in paths], "changed STEP")
    result = compare(a, b)
    return dict(
        inputs=before, reference=a, actual=b, result=result, summary=totals([result], bands)
    )


def nominal(recipe):
    fluted_module.mesh(recipe)  # Validate the recipe domain before construction.
    return measure(channel_step_module.build(recipe))


def inspect_step(folder, target):
    step = folder / "part.step"
    record = folder / "record.json"
    hashes = [digest(p) for p in (step, record)]
    own = nominal(json.loads(record.read_text())["recipe"])
    actual = measure(channel_repair_module.reopen(step))
    check(hashes == [digest(p) for p in (step, record)], "changed part")
    return dict(
        hashes=hashes,
        actual=actual,
        predicted_nominal=own,
        target=compare(target, actual),
        transfer=compare(own, actual),
    )


def replay(root, dataset, bands):
    import formacad.eval.metric_replay as metric_replay_module
    import formacad.data.metric_examples as metric_examples_module

    manifest = dataset / "manifest.json"
    summary = root / "summary.json"
    before = [digest(p) for p in (manifest, summary)]
    meta = json.loads(summary.read_text())
    check(meta["private"] is True and meta["manifest"] == before[0], "wrong replay manifest")
    arms = meta["weights"]
    check(
        arms
        and set(arms) == set(meta["summary"])
        and all(re.fullmatch("[a-z][a-z0-9_]{0,31}", k) for k in arms),
        "invalid replay arms",
    )
    counts = {v["attempts"] for v in meta["summary"].values()}
    cases = json.loads(manifest.read_text())["test"]
    check(len(counts) == 1 and 0 < min(counts) <= len(cases), "invalid replay size")
    rows = []
    for i, item in enumerate(cases[: min(counts)]):
        folder = root / f"case-{i:03}"
        scores = json.loads((folder / "score.json").read_text())
        check(
            set(scores) == set(arms) and item["index"] == metric_examples_module.START["test"] + i,
            "wrong replay case",
        )
        with tempfile.TemporaryDirectory() as tmp:
            expected = Path(tmp) / "capture.npz"
            recipe, key = metric_replay_module.capture(item["index"], expected)
            with (
                np.load(expected, allow_pickle=False) as a,
                np.load(folder / "capture.npz", allow_pickle=False) as b,
            ):
                check(
                    key == item["key"]
                    and set(a.files) == set(b.files)
                    and all(np.array_equal(a[k], b[k]) for k in a.files),
                    "wrong capture",
                )
        goal = 0 if recipe["through"] == recipe["channels"] else recipe["channels"]
        targets = dict(draft=nominal(recipe), edited=nominal(dict(recipe, through=goal)))
        row = dict(index=i, targets=targets, arms={})
        for arm, weight in arms.items():
            status = scores[arm]["status"]
            check(status in ("ask", "correct", "wrong", "failed"), "unknown outcome")
            result = dict(status=status, draft=None, edited=None)
            draft = folder / arm / "draft"
            if status != "failed" or (draft / "review.json").exists():
                review = json.loads((draft / "review.json").read_text())
                check(
                    review["weights"] == weight
                    and review["artifacts"]["part.step"] == digest(draft / "part.step")
                    and review["artifacts"]["record.json"] == digest(draft / "record.json")
                    and review["recipe"]
                    == json.loads((draft / "record.json").read_text())["recipe"],
                    "changed draft or checkpoint",
                )
                result["draft"] = inspect_step(draft, targets["draft"])
            if status in ("correct", "wrong"):
                edited = folder / arm / "edited"
                check(
                    json.loads((edited / "record.json").read_text())["recipe"]
                    == dict(review["recipe"], through=scores[arm]["through"]),
                    "edit differs from recorded operation",
                )
                result["edited"] = inspect_step(edited, targets["edited"])
            row["arms"][arm] = result
        rows.append(row)
        print(i, flush=True)
    check(before == [digest(p) for p in (manifest, summary)], "changed replay")
    summary = {
        arm: {
            stage: {
                kind: totals(
                    [v[kind] if v else None for v in (r["arms"][arm][stage] for r in rows)], bands
                )
                for kind in ("target", "transfer")
            }
            for stage in ("draft", "edited")
        }
        for arm in arms
    }
    return dict(inputs=before, records=rows, summary=summary)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    for name, keys in (("pair", ("reference", "candidate")), ("replay", ("root", "dataset"))):
        sub = modes.add_parser(name)
        for key in (*keys, "output"):
            sub.add_argument("--" + key, type=Path, required=True)
        sub.add_argument("--tolerance-mm", type=float, action="append")
    args = vars(p.parse_args())
    fn = audit if args.pop("mode") == "pair" else replay
    bands = args.pop("tolerance_mm") or BANDS
    check(
        len(set(bands)) == len(bands) and all(np.isfinite(t) and t > 0 for t in bands),
        "invalid tolerances",
    )
    path = args.pop("output")
    check(not path.exists(), "choose a fresh output")
    report = fn(**args, bands=bands)
    with path.open("x") as f:
        json.dump(
            dict(private=True, review_required=True, units="mm", **report),
            f,
            indent=2,
            allow_nan=False,
        )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "multi29_step": "channel_step_module",
        "organic28": "fluted_module",
        "repair29": "channel_repair_module",
        "sections23": "sections_module",
    },
)
