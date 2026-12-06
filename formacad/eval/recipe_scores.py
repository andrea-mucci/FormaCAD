"""Compare a trained disconnected control, swapped sections and the Gen-38 parent."""

import formacad.inspect.adapters as adapters_module
import formacad.models.channel_edits as channel_edits_module
import formacad.data.fluted as fluted_module
import formacad.models.intent_encoder as intent_encoder_module
import formacad.models.late_fusion as late_fusion_module
import formacad.models.shared_encoder as shared_encoder_module
import formacad.models.train_channel_encoder as train_channel_encoder_module
import formacad.models.train_shared as train_shared_module
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import torch

import formacad.data.observation_cache as observation_cache_module
from formacad.data.mesh_io import check


def overlap(prob, truth):
    a, b = prob >= 0.5, truth >= 0.5
    return float(((a & b).sum((2, 3)) / (a | b).sum((2, 3)).clamp_min(1)).mean())


def one_shape(item):
    r, guess = item
    return train_channel_encoder_module.geometry([(None, r)], [guess])


def score(editor, t, ids, pool, counts):
    recipes = [fluted_module.design(i) for i in ids]
    rows = list(zip(t.numpy(), recipes, strict=True))
    logits, actions, truth, estimates = train_channel_encoder_module.infer(
        editor, rows, intent_encoder_module.LEGACY_REPLAY
    )
    n = len(actions) // len(rows)
    metrics = list(pool.map(one_shape, zip(recipes, estimates, strict=True), chunksize=4))
    for i, (a, b, r) in enumerate(zip(logits.argmax(1), actions, truth, strict=True)):
        row = metrics[i // n]
        value = train_channel_encoder_module.truth(a, estimates[i // n])
        expected = train_channel_encoder_module.truth(b, r)
        if value == channel_edits_module.ASK:
            key = "correct_question" if expected == channel_edits_module.ASK else "missed_edit"
        else:
            key = "correct" if value == expected and row["channel_state_accuracy"] else "wrong"
        row[key] = row.get(key, 0) + 1
        guess = estimates[i // n]
        agrees = counts[i // n].tolist() == [guess["through"], guess["channels"]]
        guarded = (
            key
            if agrees
            else ("correct_question" if expected == channel_edits_module.ASK else "missed_edit")
        )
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
    check(meta["hashes"]["parent"] == train_shared_module.digest(parent), "wrong parent")
    old = shared_encoder_module.load(parent)
    models = {}
    hashes = {}
    for k in ("connected", "control"):
        path = study / (k + ".pt")
        info = torch.load(path, map_location="cpu", weights_only=True)
        check(
            info["cache"] == train_shared_module.digest(cache / "manifest.json")
            and info["connected"] == (k == "connected"),
            "wrong checkpoint",
        )
        hashes[k] = train_shared_module.digest(path)
        models[k] = late_fusion_module.load(path)
    results = {}
    details = {}
    identities = {}
    with ProcessPoolExecutor(workers) as pool:
        for split in ("test", "old_test", "real_test"):
            a = observation_cache_module.read(cache, split)
            if "ids" in a:
                identities[split] = a["ids"]
            results[split] = {"raw_sections_iou": overlap(a["raw"], a["truth"])}
            details[split] = {}
            t = a.get("t", torch.zeros(1, 11, 130))
            arms = []
            if split != "real_test":
                arms.append(("parent", old.editor, a["old"]))
                counts = (3 * a["planes"][:, -2:, 0, 0]).round().long()
                recipes = [fluted_module.design(i) for i in a["ids"]]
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
    adapters_module.save(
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


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "c": "observation_cache_module",
        "m": "late_fusion_module",
        "q": "intent_encoder_module",
        "tr": "train_shared_module",
    },
)
