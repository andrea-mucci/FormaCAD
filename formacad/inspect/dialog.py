"""Experimental two-turn axial edits. Only a separate, bound reply can request STEP."""

import hashlib
import json
import re
from pathlib import Path

from formacad.data.private_io import private_output, read_unique
from formacad.inspect import review_edit
from formacad.kernel.axial_program import require, scalar, validate

LABELS = {field + sign for field in ("width", "height", "diameter") for sign in "+-"}


def _amount(value):
    return scalar(value, 0, 10000) and value > 0


def _box(program):
    validate(program)
    require(program["solid"] == "box", "expected box stock")


def preview(program, amount, label, confidence, threshold):
    """Return an unapproved review or abstain. The magnitude is user supplied."""
    if (
        type(label) is not str
        or label not in LABELS
        or not _amount(amount)
        or not scalar(confidence, 0, 1)
        or not scalar(threshold, 0, 1)
        or confidence < threshold
    ):
        return None
    try:
        _box(program)
        field = label[:-1]
        old = program[field]
        new = old + (amount if label.endswith("+") else -amount)
        return review_edit.propose(program, dict(field=field, from_mm=old, to_mm=new))
    except ValueError:
        return None


def _turn(text):
    require(type(text) is str and text.strip() and len(text.encode()) <= 512, "invalid turn")
    return text


def _pending(program, first):
    _box(program)
    require(type(first) is dict and set(first) == {"text", "amount_mm"}, "bad first turn")
    require(_amount(first["amount_mm"]), "supply a positive change in mm")
    _turn(first["text"])
    packet = dict(schema="formacad.dialog.pending.v1", source=program, first=first)
    return dict(packet, pending_sha256=review_edit.bind(packet)["preview_sha256"])


def start(source, first, output):
    packet = _pending(read_unique(source), read_unique(first))
    output = Path(output)
    private_output(output)
    (output / "pending.json").write_text(json.dumps(packet, indent=2) + "\n")
    return dict(decision="pending", exported_for_review=False, approved=False)


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def veto(text):
    """Conservative English stop cues. A correction containing one must start over."""
    words = " ".join(re.findall(r"[a-z]+", text.casefold()))
    return bool(
        re.search(
            r"\b(cancel|stop|abort|never mind|nevermind|forget (it|that|the change)|"
            r"leave it (alone|unchanged|as is)|do (not|nothing)|don t|no change)\b",
            words,
        )
    ) or words in {"no", "no thanks"}


def review(source, pending, second, checkpoint, output, reply=None):
    from formacad.models.dialog import predict

    program, packet, follow = map(read_unique, (source, pending, second))
    require(type(packet) is dict, "bad pending state")
    first = packet.get("first")
    expected = _pending(program, first)
    require(
        json.dumps(packet, sort_keys=True) == json.dumps(expected, sort_keys=True),
        "stale source or pending turn",
    )
    require(
        type(follow) is dict
        and set(follow) in ({"pending_sha256", "text"}, {"pending_sha256", "cancel"})
        and follow["pending_sha256"] == expected["pending_sha256"],
        "reply must name the current pending turn",
    )
    if "cancel" in follow:
        require(follow["cancel"] is True, "explicit cancellation must be true")
    if "cancel" in follow or veto(_turn(follow["text"])):
        require(reply is None, "cannot export a stopped request")
        return dict(decision="stopped", exported_for_review=False, approved=False)
    turns = [first["text"], _turn(follow["text"])]
    digest = _digest(checkpoint)
    label, confidence, threshold = predict(Path(checkpoint), turns)
    require(_digest(checkpoint) == digest, "changed checkpoint")
    proposal = preview(program, first["amount_mm"], label, confidence, threshold)
    if proposal is None:
        require(reply is None, "no exportable proposal")
        return dict(
            decision="ask",
            question="Cancel, or start again with one field, direction and positive change in mm?",
            exported_for_review=False,
            approved=False,
        )
    del proposal["preview_sha256"]
    proposal.update(
        schema="formacad.dialog.review.v1",
        first=first,
        second=follow,
        checkpoint_sha256=digest,
        prediction=dict(label=label, confidence=confidence, threshold=threshold),
    )
    return dict(decision="review", **review_edit.publish(review_edit.bind(proposal), output, reply))
