"""Check historical mesh exclusions and revisit an earlier registered STEP replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import feedback41 as m, feedback41_fit as fit
from .organic16_mesh import check


def exclude(dataset, history, archives, output):
    """Read explicitly selected local manifests and older joint capture archives."""
    check(not output.exists() and history and archives, "need previous sources and fresh output")
    paths = [dataset / "manifest.json", *history, *archives]
    before = [m.digest(p) for p in paths]
    prior = set()
    for path in history:
        a = json.loads(path.read_text())
        if "groups" in a:
            groups = list(a["groups"].values())
        elif "releases" in a:
            groups = [r["rows"] for r in a["releases"].values()]
        elif "rows" in a:
            groups = [a["rows"]]
        else:
            groups = [a["train"], a["test"]]
        check(groups and any(groups), "empty history")
        prior.update(row["key"] for rows in groups for row in rows)
    for path in archives:
        with np.load(path, allow_pickle=False) as f:
            prior.update(f["hashes"].tolist())
    meta = m.data.manifest(dataset)
    keys = {r["key"] for k in m.data.START for r in meta[k]}
    check(keys.isdisjoint(prior), "historical normalized mesh collision")
    check(before == [m.digest(p) for p in paths], "changed history")
    m.organic16.write(
        output, dict(**m.data.PRIVATE, inputs=before, prior=len(prior), new=len(keys))
    )


def one(job):
    from . import precision40, replay40, shared40_data
    import tempfile

    root, editor, weights, item, i, output = job
    torch.set_num_threads(1)
    check(item["index"] == shared40_data.START["test"] + i, "unexpected historical index")
    folder = root / f"case-{i:03}"
    with np.load(folder / "capture.npz", allow_pickle=False) as f:
        obs = dict(f)
    draft = m.data.predict(m.data.model(editor), obs)
    prior = folder / "large" / "draft"
    check(
        draft == json.loads((prior / "record.json").read_text())["recipe"],
        "changed parent prediction",
    )
    prediction = m.correct(m.load(weights, m.digest(editor)), draft, obs, m.data.render(draft, obs))
    control, trace0 = fit.refine(obs, draft, draft)
    combined, trace1 = fit.refine(obs, draft, prediction)
    # Verify the original capture and nominal identity after both fits have finished.
    with tempfile.TemporaryDirectory() as tmp:
        expected = Path(tmp) / "capture.npz"
        recipe, key = replay40.capture(item["index"], expected)
        with np.load(expected, allow_pickle=False) as f:
            check(
                key == item["key"]
                and set(f.files) == set(obs)
                and all(np.array_equal(obs[k], f[k]) for k in obs),
                "wrong historical capture",
            )
    nominal = precision40.nominal(recipe)
    path = output / f"case-{i:03}"
    path.mkdir()
    scores = dict(parent=precision40.inspect_step(prior, nominal))
    for arm, r in dict(feedback=prediction, fit_only=control, combined=combined).items():
        try:
            m.export(r, path / arm)
            scores[arm] = precision40.inspect_step(path / arm, nominal)
        except (ValueError, RuntimeError) as exc:
            scores[arm] = dict(reason=str(exc), target=None, transfer=None)
    m.organic16.write(path / "score.json", dict(scores=scores, fit_only=trace0, combined=trace1))
    print(i, flush=True)
    return scores


def replay(root, paired, editor, weights, output, workers):
    from . import precision40

    paths = [root / "summary.json", paired / "manifest.json", editor, weights]
    before = [m.digest(p) for p in paths]
    meta = json.loads(paths[0].read_text())
    items = json.loads(paths[1].read_text())["test"]
    count = meta["summary"]["large"]["attempts"]
    check(
        1 <= workers <= 8
        and meta["private"] is True
        and meta["manifest"] == before[1]
        and meta["weights"]["large"] == before[2]
        and 0 < count <= len(items),
        "mismatched historical study",
    )
    check(m.load(weights, before[2])[0] == "feedback", "expected feedback correction")
    output.mkdir(parents=True, mode=0o700)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(
            pool.map(
                one,
                ((root, editor, weights, item, i, output) for i, item in enumerate(items[:count])),
            )
        )
    check(before == [m.digest(p) for p in paths], "changed inputs")
    summary = {
        k: {
            kind: precision40.totals([row[k][kind] for row in rows], precision40.BANDS)
            for kind in ("target", "transfer")
        }
        for k in rows[0]
    }
    m.organic16.write(
        output / "summary.json",
        dict(**m.data.PRIVATE, inputs=before, retrospective=True, summary=summary),
    )


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("exclude")
    a.set_defaults(run=exclude)
    for k in ("dataset", "output"):
        a.add_argument("--" + k, type=Path, required=True)
    for k in ("history", "archives"):
        a.add_argument("--" + k, type=Path, nargs="+", required=True)
    a = sub.add_parser("replay")
    a.set_defaults(run=replay)
    for k in ("root", "paired", "editor", "weights", "output"):
        a.add_argument("--" + k, type=Path, required=True)
    a.add_argument("--workers", type=int, default=2)
    args = vars(p.parse_args())
    args.pop("run")(**args)
