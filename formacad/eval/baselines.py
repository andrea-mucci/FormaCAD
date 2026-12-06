"""Frozen in-family comparison for the six Gen-43 evaluation rungs."""

from functools import lru_cache
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

from formacad.data import fluted, shared_feedback_examples

TRAIN = range(10100000, 10100768)
TEST = range(10300000, 10300096)
RUNGS = ("median", "box", "nearest", "solver", "network", "network_solver")
DISCRETE = ("channels", "through", "lobes")


def risk_curve(scores, correct, attempts):
    """Act on all successful proposals above each threshold, preserving ties."""
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct)
    if (
        not isinstance(attempts, int)
        or attempts <= 0
        or scores.ndim != 1
        or scores.shape != correct.shape
        or len(scores) > attempts
        or not np.isfinite(scores).all()
        or not np.isin(correct, [0, 1]).all()
    ):
        raise ValueError("invalid risk data")
    result = [dict(threshold=None, acted=0, coverage=0.0, risk=None)]
    order = np.argsort(-scores)
    errors = np.cumsum(~correct[order].astype(bool))
    for i, j in enumerate(order):
        if i + 1 == len(order) or scores[order[i + 1]] != scores[j]:
            result.append(
                dict(
                    threshold=float(scores[j]),
                    acted=i + 1,
                    coverage=(i + 1) / attempts,
                    risk=float(errors[i] / (i + 1)),
                )
            )
    return result


def spans(obs):
    """Robust point box, invariant to translation and independent of surface normals."""
    points = np.asarray(obs["points_mm"], float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or len(points) < 2:
        raise ValueError("invalid observations")
    lo, hi = np.quantile(points, [0.005, 0.995], axis=0)
    if np.any(hi <= lo):
        raise ValueError("degenerate point box")
    return hi - lo


def training_median(recipes):
    result = {"schema": fluted.SCHEMA}
    for key in recipes[0]:
        if key not in (*DISCRETE, "schema"):
            result[key] = float(np.median([r[key] for r in recipes]))
    # Treat categorical heads as categories. Ties go to the first class in
    # ascending order, independent of the order of the training records.
    layouts = Counter((r["channels"], r["through"]) for r in recipes)
    lobes = Counter(r["lobes"] for r in recipes)
    result["channels"], result["through"] = max(sorted(layouts), key=layouts.get)
    result["lobes"] = max(sorted(lobes), key=lobes.get)
    return result


def archive(dataset):
    root = Path(dataset)
    groups = json.loads((root / "manifest.json").read_bytes())
    shared_feedback_examples.validate(groups)
    if any(
        [row["index"] for row in groups[k]] != list(ids)
        for k, ids in (("train", TRAIN), ("test", TEST))
    ):
        raise ValueError("wrong benchmark split")
    return groups


def capture(index, dataset, groups):
    if dataset is None:
        return shared_feedback_examples.capture(index, noisy=True)
    split = "train" if index in TRAIN else "test"
    row = groups[split][index - shared_feedback_examples.START[split]]
    key = row["key"]
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid observation key")
    path = Path(dataset) / (key + ".npz")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("changed benchmark observation")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as f:
            obs = {
                k: f[k]
                for k in ("points_mm", "normals", "mask", "depth_mm", "center_mm", "pitch_mm")
            }
    return shared_feedback_examples.jitter(obs, index)


def training_boxes(dataset):
    groups = archive(dataset) if dataset is not None else None
    return np.stack([spans(capture(i, dataset, groups)) for i in TRAIN])


class Baselines:
    """Fit radius and the retrieval metric on noisy training observations only."""

    def __init__(self, dataset=None):
        self.recipes = [fluted.design(i) for i in TRAIN]
        self.median = training_median(self.recipes)
        self.boxes = training_boxes(dataset)
        self.scale = self.boxes.std(axis=0)
        radii = [r["radius_mm"] for r in self.recipes]
        self.proxy = np.linalg.lstsq(
            np.c_[np.ones(len(TRAIN)), self.boxes[:, :2]], radii, rcond=None
        )[0]

    def box(self, obs):
        x, y, z = spans(obs)
        radius = float(np.clip(np.array([1, x, y]) @ self.proxy, 1, 500))
        return dict(self.median, radius_mm=radius, height_mm=float(np.clip(z, 1, 500)))

    def nearest(self, obs):
        distance = np.linalg.norm((self.boxes - spans(obs)) / self.scale, axis=1)
        return self.recipes[int(distance.argmin())].copy()


def geometry_score(reference, proposal):
    """Use the very same per-shape scorer called by shared39_eval.score."""
    from formacad.eval import recipe_scores

    return recipe_scores.one_shape((reference, proposal))


def measure(reference, proposal, obs, held):
    from formacad.data import feedback_examples
    from formacad.models import feedback
    from formacad.solvers import feedback_fit

    original = geometry_score(reference, proposal)
    # Rank every rung using the same observable discrepancy, including
    # coverage lost through missing or extra rays. No reference information.
    rendered = feedback_examples.render(proposal, obs)
    mismatch = feedback_fit.mismatch(
        feedback.planes(obs), feedback.planes(rendered), float(obs["pitch_mm"])
    )
    errors = {
        k: abs(reference[k] - proposal[k])
        for k in reference
        if k not in (*DISCRETE, "schema", "floor_fraction")
    }
    errors["bore_radius_mm"] = abs(
        reference["radius_mm"] * reference["bore_fraction"]
        - proposal["radius_mm"] * proposal["bore_fraction"]
    )
    if reference["through"] < reference["channels"] and proposal["through"] < proposal["channels"]:
        errors["floor_z_mm"] = abs(
            reference["height_mm"] * reference["floor_fraction"]
            - proposal["height_mm"] * proposal["floor_fraction"]
        )
    return dict(
        confidence=-mismatch,
        held=held,
        errors=errors,
        genus=proposal["through"] == reference["through"],
        layout=bool(original["channel_state_accuracy"]),
        lobes=bool(original["lobe_accuracy"]),
        iou48=original["iou48"],
    )


@lru_cache(maxsize=2)
def model(path):
    from formacad.models import feedback_encoder
    import torch

    torch.set_num_threads(1)
    return feedback_encoder.load(path)


def evaluate_case(job):
    from formacad.solvers import fluted_fit
    from formacad.models import feedback_encoder

    index, obs, baselines, weights, legacy_priors = job
    if legacy_priors is not True:
        raise ValueError("legacy priors must be explicitly enabled for the frozen replay")
    truth = fluted.design(index)

    def evaluate(proposal, held):
        try:
            return measure(truth, proposal, obs, held)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            return None

    def solve(start, counts=None):
        try:
            recipe, fit = fluted_fit.refine(obs, start)
            conflict = counts is not None and counts != [recipe["channels"], recipe["through"]]
            return evaluate(recipe, bool(fit["questions"]) or conflict)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            return None

    fixed = dict(
        median=evaluate(baselines.median, False),
        box=evaluate(baselines.box(obs), False),
        nearest=evaluate(baselines.nearest(obs), False),
        solver=solve(baselines.median),
    )
    rows = []
    for path in weights:
        net = model(path)
        try:
            review = feedback_encoder.infer(net, obs)[0]
            raw = evaluate(review["recipe"], review["section_conflict"])
            fitted = solve(review["recipe"], review["section_counts"])
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            raw = fitted = None
        rows.append(dict(**fixed, network=raw, network_solver=fitted))
    return rows


def verified_weights(paths, dataset):
    import torch

    if len(paths) != 2:
        raise ValueError("two frozen feedback fits required")
    expected = digest(Path(dataset) / "manifest.json")
    seen = set()
    parents = set()
    for path in paths:
        meta = torch.load(path, map_location="cpu", weights_only=True)
        if (
            meta["arm"] != "feedback"
            or meta["hashes"]["dataset"] != expected
            or meta["training_designs"] != len(TRAIN)
            or meta["steps"] != 500
        ):
            raise ValueError("unexpected fit")
        seen.add(meta["seed"])
        parents.add(meta["hashes"]["parent"])
    if len(seen) != 2 or len(parents) != 2:
        raise ValueError("expected two independent fits")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def aggregate(rows):
    # Each element represents a unique shape. Keep both predictions together
    # when bootstrapping. Deterministic predictions are shared across fits.
    rng = np.random.default_rng(430)
    samples = rng.integers(0, len(rows), (2000, len(rows)))
    flat = [case for paired in rows for case in paired]

    def interval(values):
        v = np.asarray(values).reshape(len(rows), -1).mean(axis=1)
        return np.quantile(v[samples].mean(axis=1), [0.025, 0.975]).tolist()

    result = {}
    for arm in RUNGS:
        available = [r[arm] for r in flat if r[arm] is not None]
        metrics = dict(attempts=len(flat), completed=len(available), mae={}, curves={})
        for key in ("layout", "genus", "lobes", "iou48"):
            metrics[key] = sum(v[key] for v in available) / len(flat)
        for key in sorted({k for v in available for k in v["errors"]}):
            errors = [v["errors"][key] for v in available if key in v["errors"]]
            deltas = [
                r[arm]["errors"][key] - r["box"]["errors"][key]
                for r in flat
                if all(r[k] is not None and key in r[k]["errors"] for k in (arm, "box"))
            ]
            metrics["mae"][key] = dict(
                measured=len(errors),
                mean=float(np.mean(errors)),
                paired_with_box=len(deltas),
                minus_box=float(np.mean(deltas)) if deltas else None,
                paired_interval=interval(deltas) if len(deltas) == len(flat) else None,
            )
        for name, eligible in (
            ("all", available),
            ("guarded", [v for v in available if not v["held"]]),
        ):
            confidence = [v["confidence"] for v in eligible]
            layout = [v["layout"] for v in eligible]
            strict = [
                v["layout"] and max(v["errors"][k] for k in ("radius_mm", "height_mm")) <= 0.1
                for v in eligible
            ]
            metrics["curves"][name] = dict(
                layout=risk_curve(confidence, layout, len(flat)),
                layout_radius_height=risk_curve(confidence, strict, len(flat)),
            )
        result[arm] = metrics

    comparisons = {}
    for control in ("box", "nearest", "solver"):
        values = {}
        for key in ("layout", "genus", "iou48", "height_mm", "radius_mm"):

            def value(row):
                if row is None:
                    return None if key.endswith("_mm") else 0
                return row["errors"][key] if key.endswith("_mm") else row[key]

            pairs = [(value(r["network"]), value(r[control])) for r in flat]
            deltas = [float(a) - float(b) for a, b in pairs if a is not None and b is not None]
            values[key] = dict(
                paired=len(deltas),
                delta=float(np.mean(deltas)) if deltas else None,
                interval=interval(deltas) if len(deltas) == len(flat) else None,
            )
        comparisons[control] = values
    return dict(rungs=result, network_minus_control=comparisons)


def require_ladder(metrics):
    if tuple(metrics) != RUNGS:
        raise ValueError("report all six rungs in the declared order")
    check_anchors(metrics)


def check_anchors(metrics):
    for arm, target in (("median", 0.407), ("box", 0.671)):
        if not abs(metrics[arm]["iou48"] - target) <= 0.005:
            raise ValueError("historical anchor drift")


def run(dataset, weights, workers, legacy_priors):
    from concurrent.futures import ProcessPoolExecutor

    if legacy_priors is not True or not 1 <= workers <= 8:
        raise ValueError("enable the historical priors explicitly and choose 1 to 8 workers")
    inputs = [dataset / "manifest.json", *weights]
    before = list(map(digest, inputs))
    verified_weights(weights, dataset)
    model.cache_clear()  # Forked workers must never inherit a stale checkpoint.
    groups = archive(dataset)
    baselines = Baselines(dataset)
    jobs = ((i, capture(i, dataset, groups), baselines, weights, legacy_priors) for i in TEST)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(evaluate_case, jobs))
    if before != list(map(digest, inputs)):
        raise ValueError("changed inputs")
    metrics = aggregate(rows)
    require_ladder(metrics["rungs"])
    return dict(
        legacy_priors=True,
        base_at_zero=True,
        exact_normal_features=True,
        known_faceting=True,
        depth_noise_mm=0.1,
        designs=len(rows),
        fits=len(weights),
        private=True,
        supplied_measurements=False,
        step_round_trip=False,
        precision_source=dict(
            median="constant training control",
            box="measured spans and training radius fit",
            nearest="retrieved training recipe",
            solver="after solver, neutral start",
            network="raw network",
            network_solver="after solver, learned start",
        ),
        **metrics,
    )


def main():
    import argparse
    import os

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path, nargs=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--allow-legacy-priors", dest="legacy_priors", action="store_true", required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    try:
        if output.exists() or output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
            raise ValueError("choose a new private report outside the checkout")
        result = run(**args)
        with output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    except Exception:
        raise SystemExit(
            "Evaluation failed. Check priors, inputs, anchor agreement and output availability locally."
        ) from None
    counts = {
        k: {name: r[name] for name in ("attempts", "completed", "layout", "genus")}
        for k, r in result["rungs"].items()
    }
    print(json.dumps(dict(legacy_priors=True, rungs=counts)))


if __name__ == "__main__":
    main()
