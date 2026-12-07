"""Two reviewed edits with fresh simulated views and explicit world coordinates."""

from collections import Counter
import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from formacad.inspect import review_edit
from formacad.data import compound_examples, metrology_panel, opposing
from formacad.eval.review_edit import rejected
from formacad.kernel import compound_stock


def fixture(family, i):
    if family == "axial":
        return metrology_panel.recipe(4770000 + i)
    program = compound_stock.example(4770000 + i)
    # Equal pilot sizes prevent the old-value check from identifying the first target.
    # Alternate linked groups and independent identical profiles on a vertical line.
    pair = program["groups"]["pair"]
    pair.update(diameter=8, offsets=[[0, -22], [0, 22]])
    if i % 2:
        program["groups"] = {
            key: dict(pair, offsets=[offset])
            for key, offset in zip(("north", "south"), reversed(pair["offsets"]), strict=True)
        }
    else:
        program["groups"]["single"]["offsets"] = [[21, 0]]
    return compound_stock.validate(program)


def capture(program, seed):
    vertices, faces = review_edit.adapter(program).build(program).tessellate(0.01, 0.13)
    triangles = np.asarray([v.toTuple() for v in vertices])[np.asarray(faces)]
    obs = opposing.capture_triangles(triangles, seed)[1]
    return {k: obs[k] for k in compound_examples.FIELDS}


def intent(program, turn):
    expected = copy.deepcopy(program)
    x, y, _ = expected["center"]
    group = expected
    count = 1
    if "groups" in expected:
        groups = expected["groups"]
        name = "pair" if "pair" in groups else ("south" if turn == 0 else "north")
        group = groups[name]
        count = len(group["offsets"])
        y += -22 if turn == 0 else 22
    old = group["diameter"]
    group["diameter"] = old + 0.4
    return dict(
        frame="world",
        target_xy_mm=[x + 0.25, y - 0.25],
        affected_cuts=count,
        dimension="diameter",
        from_mm=old,
        to_mm=old + 0.4,
    ), expected


def trial(family, i, root, counts, *, legacy):
    program = fixture(family, i)
    previous = None
    for turn in range(2):
        folder = root / str(turn)
        folder.mkdir()
        if "groups" in program:
            program["groups"] = dict(reversed(program["groups"].items()))
        request, expected = intent(program, turn)
        obs = capture(program, 4771000 + 2 * i + turn)
        source, change, camera, answer = [
            folder / k for k in ("source", "change", "camera.npz", "answer")
        ]
        np.savez(camera, **obs)
        source.write_text(json.dumps(program))
        change.write_text(json.dumps(request))
        counts["submitted"] += 1
        try:
            review_edit.run(source, change, folder / "preview", observation=camera, legacy=legacy)
        except ValueError:
            counts["refused"] += 1
            return
        proposal = review_edit.read(folder / "preview/review/preview.json")
        if proposal["proposed"] != expected:
            counts["wrong_preview"] += 1
            return
        counts["correct_preview"] += 1
        if previous is not None:
            counts["stale_blocked"] += rejected(lambda: review_edit.check_reply(proposal, previous))
        previous = dict(preview_sha256=proposal["preview_sha256"], export_for_review=True)
        answer.write_text(json.dumps(previous))
        review_edit.run(source, change, folder / "export", answer, camera, legacy=legacy)
        program = review_edit.read(folder / "export/review/draft/program.json")
        if program != expected:
            raise ValueError("changed program")
        counts["reopened"] += 1
        if turn == 0 and family == "compound" and i % 2:
            # Another valid, equally sized hole is a plausible operator mistake.
            other = dict(request, target_xy_mm=[program["center"][0], program["center"][1] + 22])
            alternative = review_edit.spatial_proposal(
                review_edit.read(source), other, obs, legacy=legacy
            )
            counts["wrong_coordinate_preview"] += alternative["proposed"] != expected
            counts["changed_target_blocked"] += rejected(
                lambda: review_edit.check_reply(alternative, previous)
            )
    counts["complete"] += 1


def run(n=48, *, legacy=True):
    result = {}
    for family in ("axial", "compound"):
        counts = Counter(designs=n, planned_edits=2 * n, errors=0, wrong_preview=0, refused=0)
        for i in range(n):
            try:
                with TemporaryDirectory() as temp:
                    trial(family, i, Path(temp), counts, legacy=legacy)
            except Exception:
                counts["errors"] += 1
        counts["unreached"] = 2 * n - counts["submitted"]
        result[family] = dict(counts)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--screen-dimensions",
        action="store_true",
        help="Run the current screen instead of the historical replay",
    )
    result = run(legacy=not parser.parse_args().screen_dimensions)
    print(json.dumps(result))
    raise SystemExit(
        int(
            any(
                row["errors"]
                or row["wrong_preview"]
                or row.get("stale_blocked", 0) != row.get("complete", 0)
                or row.get("changed_target_blocked", 0) != row.get("wrong_coordinate_preview", 0)
                for row in result.values()
            )
        )
    )
