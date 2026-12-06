"""Rebuild a reviewed Gen-38 channel proposal after explicit dimension confirmation."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

import formacad.models.channel_edits as channel_edits_module
import formacad.inspect.adapters as adapters_module
from formacad.data.mesh_io import check


def confirm(record, review, count):
    recipe = record["recipe"]
    check(review["recipe"] == recipe and review["review_required"] is True, "stale review")
    if record.get("origin") in ("shared39_estimate", "shared40_estimate", "shared42_estimate"):
        check(
            review.get("section_conflict") is False
            and review.get("section_counts") == [recipe["channels"], recipe["through"]],
            "section count conflict",
        )
    if record.get("origin") in (
        "shared38_estimate",
        "shared39_estimate",
        "shared40_estimate",
        "shared42_estimate",
    ):
        status, action, value = review["status"], review["intent"], review["proposed_through"]
    else:
        check(record.get("origin") == "view38_estimate", "unexpected draft")
        if review.get("requested"):
            check(
                tuple(review.get("measured_channels_and_through", ()))
                == (recipe["channels"], recipe["through"]),
                "opening count conflict",
            )
        edit = review.get("edit", {})
        status, action, value = (
            edit.get("status"),
            edit.get("action"),
            edit.get("predicted_through"),
        )
    check(status == "proposal" and action in channel_edits_module.ACTIONS, "no proposal to confirm")
    expected = channel_edits_module.target(
        channel_edits_module.ACTIONS.index(action), recipe["channels"], recipe["through"]
    )
    check(
        type(value) is type(count) is int
        and expected != channel_edits_module.ASK
        and value == expected == count,
        "review the proposed through count",
    )
    return dict(status="proposal", action=action, predicted_through=count, review_required=True)


def artifacts(draft):
    names = ["record.json", "observations.npz", "part.stl"]
    if (draft / "part.step").exists():
        names.append("part.step")
    return {k: adapters_module.digest(draft / k) for k in names}


def revise(draft, output, count, step=False):
    record = json.loads((draft / "record.json").read_text())
    review = json.loads((draft / "review.json").read_text())
    check(review.get("artifacts") == artifacts(draft), "changed draft artifacts")
    decision = confirm(record, review, count)
    with np.load(draft / "observations.npz", allow_pickle=False) as arrays:
        return channel_edits_module.validated_edit(
            record, arrays, output, step, lambda *_: decision
        )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("draft", type=Path)
    p.add_argument("--confirm-through", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--step", action="store_true")
    a = p.parse_args()
    print(json.dumps(revise(a.draft, a.output, a.confirm_through, a.step)))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"m": "channel_edits_module", "tools34": "adapters_module"}
)
