"""Reviewed percentage edits for recovered profiles and ribbons, with one-step undo."""

import argparse
import copy
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

import formacad.cli.profile_generation as profile_generation_module
import formacad.data.sources as sources_module
import formacad.solvers.profile as profile_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.ribbon as ribbon_module
import formacad.kernel.sections as sections_module
from formacad.cli.occupancy_generation import read
from formacad.models.profile_encoder import digest
from formacad.data.mesh_io import check


def propose(recipe, text, previous=None):
    text = " ".join(text.lower().strip().rstrip(".!?").split())
    if text in ("undo", "undo that"):
        check(
            previous
            and previous.get("after") == digest(recipe)
            and isinstance(previous.get("original"), dict)
            and previous.get("before") == digest(previous["original"]),
            "no matching previous edit",
        )
        return previous["original"]
    m = re.fullmatch(
        r"(increase|decrease) (?:the )?(height|width|hole [1-9][0-9]?) by ([0-9]{1,2}(?:[.][0-9]{1,2})?)%",
        text,
    )
    check(m, "specify a dimension and percentage, for example increase height by 10%")
    direction, target, value = m.groups()
    check(0 < float(value) <= 50, "choose a change above zero and at most 50%")
    factor = 1 + float(value) * (1 if direction == "increase" else -1) / 100
    r = copy.deepcopy(recipe)
    if r.get("schema") == profile_module.SCHEMA:
        if target == "height":
            r["height_mm"] *= factor
        else:
            check(target.startswith("hole "), "choose extrusion height or a numbered hole")
            i = int(target.split()[1]) - 1
            check(i < len(r["holes_mm"]), "choose an existing hole number")
            ring = np.asarray(r["holes_mm"][i], float)
            center = (ring.min(0) + ring.max(0)) / 2
            r["holes_mm"][i] = (center + factor * (ring - center)).tolist()
    else:
        check(
            r.get("schema") == ribbon_module.SCHEMA and target in ("height", "width"),
            "choose ribbon width or height, or provide a supported profile",
        )
        r["section_scale"][int(target == "height")] *= factor
    return r


def edit(
    source, instruction, output, *, propose_fn=propose, rebuild_fn=profile_generation_module.rebuild
):
    check(not output.exists(), "choose a fresh output")
    recipe = read(source / "recipe.json")
    previous = read(source / "decision.json") if (source / "decision.json").exists() else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "edit"
        stage.mkdir()
        try:
            revised = propose_fn(recipe, instruction, previous)
            before = channel_repair_module.reopen(source / "part.step")
            after = rebuild_fn(revised, stage / "part.step")
            check(
                sections_module.genus(before) == sections_module.genus(after),
                "changed tunnel count",
            )
            sources_module.write(stage / "recipe.json", revised)
            decision = dict(
                status="proposal",
                review_required=True,
                original=recipe,
                before=digest(recipe),
                after=digest(revised),
            )
        except (ValueError, RuntimeError) as exc:
            (stage / "part.step").unlink(missing_ok=True)
            decision = dict(status="ask", reason=str(exc))
        sources_module.write(stage / "decision.json", decision)
        stage.rename(output)
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("instruction")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(edit(args.source, args.instruction, args.output), indent=2))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "generate31": "profile_generation_module",
        "o": "sources_module",
        "profile31": "profile_module",
        "repair29": "channel_repair_module",
        "ribbon31": "ribbon_module",
        "sections23": "sections_module",
    },
)
