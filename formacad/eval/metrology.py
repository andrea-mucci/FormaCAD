"""Paired visible-view benchmark with fixed weights and separate solver calibration."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from formacad.data import axial_examples as data, metrology_panel, opposing
from formacad.eval import axial as study, axial_confirmation, report
from formacad.eval.axial_report import LABELS
from formacad.eval.baselines import RUNGS, risk_curve
from formacad.inspect import uncertainty
from formacad.kernel.section_loft import tessellate
from formacad.models import axial, train_axial
from formacad.solvers import axial_fit, measured_stock

VIEWS = ("3", "6")
SEEDS = axial_confirmation.SEEDS


class Controls:
    def __init__(self):
        self.training = [data.recipe("train", i) for i in range(data.COUNTS["train"])]
        self.prior = axial_fit.constant(self.training)
        self.spans = np.array([study.values(p)[:3] for p in self.training])
        self.scale = self.spans.std(0)

    def predict(self, obs, nets):
        spans, center = opposing.measure(obs)
        distance = np.linalg.norm((self.spans - spans) / self.scale, axis=1)
        prior = self.prior
        fixed = dict(
            median=prior,
            box=measured_stock.stock(
                spans, center, prior["solid"], prior["through"], prior["diameter"], prior["depth"]
            ),
            nearest=dict(self.training[distance.argmin()], center=center.tolist()),
            solver=study.attempt(lambda: measured_stock.predict_solver(obs)),
        )
        rows = []
        for net in nets:
            raw = study.attempt(lambda: measured_stock.rescale(obs, axial.predict(net, obs)))
            fitted = study.attempt(lambda: measured_stock.predict_solver(obs, raw)) if raw else None
            rows.append(dict(**fixed, network=raw, network_solver=fitted))
        return rows


def observe(seed, truth):
    shape = axial_confirmation.reference(truth)
    return opposing.capture_triangles(tessellate(shape), seed)


def score(obs, proposal, truth):
    if proposal is None:
        return None
    return study.attempt(lambda: study.measure(obs, proposal, truth))


def evaluate(controls, nets, seed, truth):
    result = {}
    for view, obs in zip(VIEWS, observe(seed, truth), strict=True):
        rows = controls.predict(obs, nets)
        # Reuse identical programs within a design. Never resample repeated seeds as designs.
        cache = {}
        scores = []
        for row in rows:
            scored = {}
            for key, program in row.items():
                tag = json.dumps(program, sort_keys=True)
                if tag not in cache:
                    cache[tag] = score(obs, program, truth)
                scored[key] = cache[tag]
            scores.append(scored)
        result[view] = dict(
            scores=scores, solver=rows[0]["solver"] if scores[0]["solver"] else None
        )
    return result


def ladder(pairs):
    if not pairs or any(
        len(pair) != len(SEEDS)
        or any(set(r) != set(RUNGS) for r in pair)
        or any(pair[0][k] != pair[1][k] for k in RUNGS[:4])
        for pair in pairs
    ):
        raise ValueError("incomplete or unpaired ladder")
    result = {}
    for key in RUNGS:
        # Each nonlearned estimate occurs once per design.
        rows = [row for pair in pairs for row in (pair[:1] if key in RUNGS[:4] else pair)]
        valid = [r[key] for r in rows if r[key]]
        delta = [
            np.subtract(r[key]["errors"], r["box"]["errors"]) for r in rows if r[key] and r["box"]
        ]
        result[key] = dict(
            attempts=len(rows),
            measured=len(valid),
            mae=study.average([v["errors"] for v in valid]),
            minus_box=study.average(delta),
            paired=len(delta),
            curve=risk_curve([v["score"] for v in valid], [v["passed"] for v in valid], len(rows)),
            **{m: sum(int(v[m]) for v in valid) for m in ("topology", "operations", "passed")},
        )
    return result


def contrasts(cases):
    rng = np.random.default_rng(4503)
    indices = rng.integers(len(cases), size=(5000, len(cases)))
    rates = {
        (view, key): np.array(
            [
                np.mean([int(bool(r[key] and r[key]["passed"])) for r in c[view]["scores"]])
                for c in cases
            ]
        )
        for view in VIEWS
        for key in RUNGS
    }

    def interval(delta):
        return [float(delta.mean()), *np.quantile(delta[indices].mean(1), [0.025, 0.975]).tolist()]

    return dict(
        extra_views={k: interval(rates["6", k] - rates["3", k]) for k in RUNGS},
        network_minus={
            v: {k: interval(rates[v, "network"] - rates[v, k]) for k in RUNGS[1:4]} for v in VIEWS
        },
        learned_start={v: interval(rates[v, "network_solver"] - rates[v, "solver"]) for v in VIEWS},
    )


def policy(calibration, cases, truths):
    result = dict(
        attempts=len(cases),
        covered=0,
        review=0,
        wrong_review=0,
        asked=0,
        fields=0,
        by_field=dict.fromkeys(uncertainty.FIELDS, 0),
        answered=0,
        with_supplied_pass=0,
    )
    for case, truth in zip(cases, truths, strict=True):
        prediction = case["solver"]
        decision = uncertainty.assess(calibration, prediction)
        result["covered"] += int(uncertainty.covers(decision, truth))
        passed = bool(case["scores"][0]["solver"] and case["scores"][0]["solver"]["passed"])
        if decision["decision"] == "review":
            result["review"] += 1
            result["wrong_review"] += int(not passed)
            result["with_supplied_pass"] += int(passed)
            continue
        result["asked"] += 1
        fields = decision["ask_fields"]
        for key in fields:
            result["by_field"][key] += 1
        result["fields"] += len(fields)
        if prediction is None or any(prediction[k] != truth[k] for k in ("solid", "through")):
            continue
        # Counterfactual only. Perfect replies cannot silently repair the operation class.
        supplied = {k: uncertainty.values(truth)[k] for k in fields}
        corrected = study.attempt(
            lambda: uncertainty.assess(calibration, prediction, supplied)["program"]
        )
        if corrected is not None:
            result["answered"] += 1
            result["with_supplied_pass"] += int(
                abs(study.values(corrected) - study.values(truth)).max() <= study.LIMIT
            )
    return result


def summarize(panel, evidence):
    cases = evidence["confirmation"]
    if any(len(evidence[k]) != len(panel[k]) for k in panel):
        raise ValueError("missing attempts")
    summary = dict(contrasts=contrasts(cases), arms={})
    files = {}
    for view in VIEWS:
        calibration = uncertainty.calibrate(
            [
                (truth, item[view])
                for (_, truth), item in zip(
                    panel["calibration"], evidence["calibration"], strict=True
                )
            ]
        )
        files[f"solver-{view}"] = dict(views=int(view), calibration=calibration)
        arm = [c[view] for c in cases]
        summary["arms"][view] = dict(
            rungs=ladder([c["scores"] for c in arm]),
            policy=policy(calibration, arm, [truth for _, truth in panel["confirmation"]]),
        )
    return dict(summary=summary, **files)


def render(summary):
    parts = []
    for view, arm in summary["arms"].items():
        rows = arm["rungs"]
        parts.append(f"### {view} views")
        parts.append(
            report.table(
                rows,
                [
                    "Measured",
                    "Genus",
                    "Operations",
                    "Joint",
                    "Width / length / height MAE",
                    "Diameter / depth MAE",
                    "Center XYZ MAE",
                ],
                lambda r: [
                    *[
                        report.counts(r[k], r["attempts"])
                        for k in ("measured", "topology", "operations", "passed")
                    ],
                    *[
                        " / ".join(map(report.number, r["mae"][a:b])) if r["mae"] else "—"
                        for a, b in ((0, 3), (3, 5), (5, 8))
                    ],
                ],
                labels=LABELS,
            )
        )
        parts.append(
            report.table(
                rows,
                [
                    "MAE difference from b, same eight fields",
                    "Coverage / risk up to 25%",
                    "Up to 50%",
                    "Up to 100%",
                ],
                lambda r: [
                    " / ".join(map(report.number, r["minus_box"])) if r["minus_box"] else "—",
                    *report.operating(r["curve"]),
                ],
                labels=LABELS,
            )
        )
    return "\n\n".join(parts)


def inputs(root, models, panel):
    stamp = train_axial.fingerprint(root)
    paths = [models / f"{seed}.pt" for seed in SEEDS]
    for seed, path in zip(SEEDS, paths, strict=True):
        meta = torch.load(path, map_location="cpu", weights_only=True)
        if (
            meta["seed"] != seed
            or meta["training_sha256"] != stamp
            or meta.get("rays_only") is not True
            or meta["epochs"] != 60
        ):
            raise ValueError("unmatched frozen weights")
    return paths, dict(
        private=True,
        release=stamp,
        weights=[data.digest(p) for p in paths],
        panel=axial_confirmation.digest(panel),
    )


def write(folder, key, value):
    with (folder / f"{key}.json").open("x") as stream:
        json.dump(value, stream, allow_nan=False)


def run(root, models, output, verify=False):
    panel = metrology_panel.frozen()
    paths, stamp = inputs(root, models, panel)
    if verify:
        evidence = json.loads((output / "evidence.json").read_text())
        if evidence["inputs"] != stamp:
            raise ValueError("changed inputs")
    else:
        train_axial.private_output(output)
        evidence = dict(inputs=stamp, calibration=[], confirmation=[])
        for seed, truth in panel["calibration"]:
            evidence["calibration"].append(
                {
                    v: study.attempt(lambda: measured_stock.predict_solver(obs))
                    for v, obs in zip(VIEWS, observe(seed, truth), strict=True)
                }
            )
        controls = Controls()
        nets = [axial.load(path) for path in paths]
        for seed, truth in panel["confirmation"]:
            evidence["confirmation"].append(evaluate(controls, nets, seed, truth))
        write(output, "evidence", evidence)
    results = summarize(panel, evidence)
    for key, value in results.items():
        if verify:
            if json.loads((output / f"{key}.json").read_text()) != value:
                raise ValueError("changed report or calibration")
        else:
            write(output, key, value)
    return render(results["summary"])


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "models", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))
