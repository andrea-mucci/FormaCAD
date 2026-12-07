"""Train a private opening router on synthetic phrases and explicitly reviewed local pairs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import torch

import formacad.data.edit_cards as edit_cards_module
import formacad.models.language as language_module
from formacad.data.sources import blob, unique, write
from formacad.data.mesh_io import check

# Project-written templates. These must never be counted as contributed prose.
TRAIN = {
    "solid": (
        "make it solid",
        "close up the void",
        "plug the bore completely",
        "fill this hole",
        "eliminate the hollow core",
        "restore material throughout",
        "turn it into a solid shape",
        "fill everything inside",
        "leave no opening",
        "seal the whole cavity",
        "solidify the object",
        "get rid of the entire recess",
    ),
    "cavity": (
        "create a pocket",
        "make a cup",
        "put a floor under the hole",
        "add a base",
        "close the lower end",
        "cap the bottom",
        "keep material underneath the recess",
        "hollow it from above",
        "create a blind opening",
        "seal just the underside",
        "add a bottom face",
        "turn this into a container",
    ),
    "through": (
        "cut all the way through",
        "make a tube",
        "delete the base",
        "open the underside",
        "pierce both ends",
        "remove the floor",
        "drill a through hole",
        "let light pass through",
        "cut out the bottom",
        "open both ends",
        "clear a passage from top to bottom",
        "take away the cap underneath",
    ),
    "ask": (
        "change this",
        "make it better",
        "edit the hole",
        "modify the inside",
        "adjust the walls",
        "do something",
        "fix the shape",
        "make it different",
        "change the profile",
        "revise the part",
        "make another one",
        "change the opening",
    ),
}
PROBES = {
    "solid": (
        "pack the bore with material",
        "I want a solid core again",
        "please plug every void",
        "erase the whole hollow region",
    ),
    "cavity": (
        "give the recess a floor",
        "cover only the lower opening",
        "I need a cup shaped interior",
        "close it underneath",
    ),
    "through": (
        "take the floor out",
        "I need a passage right through it",
        "open up the lower end",
        "bore from end to end",
    ),
    "ask": (
        "change the bore somehow",
        "adjust it please",
        "make a pocket or a tube",
        "make the wall 4 mm thick",
    ),
}


def reviewed(path):
    refs = {r["id"]: r for r in edit_cards_module.cards("train")}
    out = []
    seen = set()
    for line in blob(path.parent, path.name, 16 * 1024**2).splitlines():
        r = json.loads(line, object_pairs_hook=unique)
        check(
            r.get("split") == "train"
            and r.get("decision") == "accepted"
            and r.get("review_required") is False
            and all(
                r.get(k) is True
                for k in ("eligible_for_exact_edit", "human_authored", "consent_local_only")
            ),
            "only accepted local training pairs are eligible",
        )
        check(
            re.fullmatch("[a-z0-9_-]{3,32}", r["author"])
            and isinstance(r["text"], str)
            and 5 <= len(r["text"].strip()) <= 800,
            "invalid writer or instruction",
        )
        ref = refs.get(r["id"])
        check(
            ref
            and all(r[k] == v for k, v in ref.items())
            and r["source_operation"] == edit_cards_module.operation(ref["before"]),
            "unknown or changed geometry pair",
        )
        key = (r["author"], r["id"])
        check(key not in seen, "duplicate writer and card")
        seen.add(key)
        out.append(r)
    check(out, "empty review")
    return out


def synthetic(probes=False):
    bank = PROBES if probes else TRAIN
    for source in language_module.KINDS:
        for target, phrases in bank.items():
            if target == source:
                continue
            for phrase in phrases:
                for prefix in ("",) if probes else ("", "please ", "can you "):
                    yield source, prefix + phrase, target


def fit(rows=()):
    torch.manual_seed(2101)
    examples = list(synthetic())
    # Weight each accepted contribution like a small phrase family.
    examples.extend([(r["source_operation"], r["text"], r["target"]) for r in rows] * 6)
    x = torch.from_numpy(np.stack([language_module.features(s, t) for s, t, _ in examples]))
    y = torch.tensor([language_module.LABELS.index(k) for _, _, k in examples])
    model = language_module.network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.014, weight_decay=0.02)
    for _ in range(55):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y, label_smoothing=0.04)
        check(torch.isfinite(loss).item(), "nonfinite loss")
        loss.backward()
        opt.step()
    return model.eval()


def train(path, output):
    rows = reviewed(path) if path else []
    model = fit(rows)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    checkpoint = output / "model.pt"
    torch.save(
        dict(
            schema=language_module.SCHEMA,
            labels=list(language_module.LABELS),
            model=model.state_dict(),
        ),
        checkpoint,
    )
    write(
        output / "training.json",
        dict(
            seed=2101,
            human_rows=len(rows),
            writers=len({r["author"] for r in rows}),
            synthetic_examples=len(list(synthetic())),
            parameters=sum(p.numel() for p in model.parameters()),
            review_sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path else None,
            weights_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        ),
    )
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    train(a.reviewed, a.output)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"cards20": "edit_cards_module", "lang": "language_module"}
)
