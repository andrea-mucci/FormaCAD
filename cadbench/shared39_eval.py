"""Compare a trained disconnected control, swapped sections and the Gen-38 parent."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import shared39_cache as c
from .organic16_mesh import check

m, q, tr = c.m, c.q, c.tr


def overlap(prob, truth):
    a, b = prob >= 0.5, truth >= 0.5
    return float(((a & b).sum((2, 3)) / (a | b).sum((2, 3)).clamp_min(1)).mean())


def one_shape(item):
    r, guess = item
    return q.base.geometry([(None, r)], [guess])


def score(editor, t, ids, pool, counts):
    recipes = [tr.v.data.organic28.design(i) for i in ids]
    rows = list(zip(t.numpy(), recipes, strict=True))
    logits, actions, truth, estimates = q.base.infer(editor, rows, q.TEST)
    n = len(actions) // len(rows)
    metrics = list(pool.map(one_shape, zip(recipes, estimates, strict=True), chunksize=4))
    for i, (a, b, r) in enumerate(zip(logits.argmax(1), actions, truth, strict=True)):
        row = metrics[i // n]
        value = q.base.truth(a, estimates[i // n])
        expected = q.base.truth(b, r)
        if value == q.m.ASK:
            key = "correct_question" if expected == q.m.ASK else "missed_edit"
        else:
            key = "correct" if value == expected and row["channel_state_accuracy"] else "wrong"
        row[key] = row.get(key, 0) + 1
        guess = estimates[i // n]
        agrees = counts[i // n].tolist() == [guess["through"], guess["channels"]]
        guarded = key if agrees else ("correct_question" if expected == q.m.ASK else "missed_edit")
        row["guarded_" + guarded] = row.get("guarded_" + guarded, 0) + 1
    result = {
        k: float(np.mean([a[k] for a in metrics]))
        for k in (
            "iou48",
            "channel_state_accuracy",
            "lobe_accuracy",
            "radius_mae_mm",
            "height_mae_mm",
        )
    }
    result.update(
        {
            k: sum(a.get(k, 0) for a in metrics)
            for k in (
                "correct",
                "wrong",
                "correct_question",
                "missed_edit",
                "guarded_correct",
                "guarded_wrong",
                "guarded_correct_question",
                "guarded_missed_edit",
            )
        }
    )
    result.update(shapes=len(rows), intent=float((logits.argmax(1) == actions).float().mean()))
    return result, metrics


@torch.inference_mode()
def run(cache, parent, study, output, workers):
    check(1 <= workers <= 8, "choose one to eight workers")
    check(not output.exists(), "use a fresh report")
    meta = json.loads((cache / "manifest.json").read_text())
    check(meta["hashes"]["parent"] == tr.digest(parent), "wrong parent")
    old = m.s.load(parent)
    models = {}
    hashes = {}
    for k in ("connected", "control"):
        path = study / (k + ".pt")
        info = torch.load(path, map_location="cpu", weights_only=True)
        check(
            info["cache"] == tr.digest(cache / "manifest.json")
            and info["connected"] == (k == "connected"),
            "wrong checkpoint",
        )
        hashes[k] = tr.digest(path)
        models[k] = m.load(path)
    results = {}
    details = {}
    identities = {}
    with ProcessPoolExecutor(workers) as pool:
        for split in ("test", "old_test", "real_test"):
            a = c.read(cache, split)
            if "ids" in a:
                identities[split] = a["ids"]
            results[split] = {"raw_sections_iou": overlap(a["raw"], a["truth"])}
            details[split] = {}
            t = a.get("t", torch.zeros(1, 11, 130))
            arms = []
            if split != "real_test":
                arms.append(("parent", old.editor, a["old"]))
                counts = (3 * a["planes"][:, -2:, 0, 0]).round().long()
                recipes = [tr.v.data.organic28.design(i) for i in a["ids"]]
                wanted = torch.tensor([[r["through"], r["channels"]] for r in recipes])
                results[split]["count_state_accuracy"] = float(
                    (counts == wanted).all(1).float().mean()
                )
            for k, net in models.items():
                obs, maps, _ = net.bridge(t, a["planes"])
                results[split][k + "_sections_iou"] = overlap(maps.sigmoid(), a["truth"])
                if split != "real_test":
                    arms.append((k, net.editor, obs))
                    if net.connected:
                        arms.append(
                            ("swapped", net.editor, net.bridge(t, a["planes"].roll(1, 0))[0])
                        )
            for name, editor, obs in arms:
                result, rows = score(editor, obs, a["ids"], pool, counts)
                results[split][name] = result
                details[split][name] = rows
                print(split, name, result, flush=True)
    q.tools34.save(
        output,
        dict(private=True, weights=hashes, results=results, details=details, identities=identities),
    )


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "parent", "study", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
