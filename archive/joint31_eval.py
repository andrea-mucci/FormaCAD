"""Measure channel correction on new fluted shapes and replay reviewed STEP conversations."""

import argparse
import json
import os
from pathlib import Path

import torch

from . import joint30 as j, joint30_refine, joint30_train, joint31, multi29 as m, organic28
from .organic16_mesh import check


def source(i):
    return dict(organic28.design(3300000 + i), lobes=9 + i % 2)


def state(r):
    return r["channels"], r["through"]


@torch.inference_mode()
def compare(net, count, control=False):
    rows = []
    raw = []
    fitted = []
    corrected = []
    supported = rescued = lost = 0
    for i in range(count):
        r = source(i)
        _, a = organic28.sample(r)
        if control:
            draft = joint30_refine.control(a)
        else:
            _, s, lobes, p = net(j.observe(a), torch.zeros((1, m.LENGTH), dtype=torch.long))
            draft = j.recipe(int(s.argmax()), int(lobes.argmax()), p[0].numpy())
        fit = joint30_refine.refine(draft, a)
        new, reason = joint31.channels(fit, a)
        supported += reason == "supported"
        rescued += state(fit) != state(r) and state(new) == state(r)
        lost += state(fit) == state(r) and state(new) != state(r)
        rows.append((None, r))
        raw.append(draft)
        fitted.append(fit)
        corrected.append(new)
    return dict(
        size="geometry_control" if control else net.size,
        supported=supported,
        rescued=rescued,
        lost=lost,
        **{
            name: joint30_train.geometry(rows, values)
            for name, values in (("raw", raw), ("fit", fitted), ("checked", corrected))
        },
    )


def replay(bundle, folder, r):
    _, obs = organic28.sample(r)
    draft = folder / "draft"
    record = j.reconstruct(bundle[0], obs, draft, True, True, True)
    action = 3 if r["channels"] == r["through"] else 2
    target = m.target(action, *state(r))
    result = dict(
        source_match=state(record["recipe"]) == state(r),
        edit_match=False,
        undo_exact=False,
        steps=1,
        max_volume_error=record["step"]["relative_volume_error"],
    )
    for name, src, text in (
        ("first", draft, m.SHIFT[action]),
        ("undo", folder / "first", "undo that"),
    ):
        decision = joint31.edit(bundle, src, text, folder / name, True)
        if decision["status"] != "proposal":
            result["asked_at"] = name
            break
        result["steps"] += 1
        result["max_volume_error"] = max(
            result["max_volume_error"], decision["step"]["relative_volume_error"]
        )
        rebuilt = json.loads((folder / name / "record.json").read_text())
        if name == "first":
            result["edit_match"] = state(rebuilt["recipe"]) == (r["channels"], target)
        else:
            result["undo_exact"] = (
                rebuilt["recipe"] == record["recipe"]
                and rebuilt["mesh"]["normalized_sha256"] == record["mesh"]["normalized_sha256"]
            )
    return result


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    model = p.add_mutually_exclusive_group(required=True)
    model.add_argument("--weights", type=Path)
    model.add_argument("--control", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--sessions", type=int, default=0)
    args = p.parse_args()
    check(0 <= args.sessions <= args.count <= 64 and args.count > 0, "invalid suite size")
    args.output.mkdir(parents=True)
    check(not args.control or not args.sessions, "sessions require a trained editor")
    bundle = None if args.control else j.load(args.weights)
    report = compare(None if args.control else bundle[0], args.count, args.control)
    print(report, flush=True)
    report["sessions"] = []
    for i in range(args.sessions):
        row = replay(bundle, args.output / f"session-{i:03}", source(i))
        print(i, row, flush=True)
        report["sessions"].append(row)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
