"""Local opening edit routing, clarification and editable CAD export."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import torch
from torch import nn

import formacad.data.edit_cards as edit_cards_module
import formacad.solvers.edits as edits_module
import formacad.solvers.generated_edits as generated_edits_module
import formacad.kernel.loft as loft_module
from formacad.data.sources import blob, unique, write
from formacad.data.mesh_io import check

SCHEMA = "formacad.private.language21.v1"
KINDS = ("solid", "cavity", "through")
LABELS = (*KINDS, "ask")
SIZE = 2048
MIN_SCORE = 0.60
MIN_MARGIN = 0.20


def words(text):
    check(isinstance(text, str) and len(text) <= 800, "expected at most 800 characters")
    return re.findall("[a-z]+", text.lower())


def features(source, text):
    check(source in KINDS, "unsupported source")
    tokens = words(text)
    x = np.zeros(SIZE + len(KINDS), dtype=np.float32)
    phrase = " ".join(tokens)
    for w in tokens:
        padded = "^" + w + "$"
        for n in (3, 4, 5):
            for j in range(len(padded) + 1 - n):
                key = padded[j : j + n].encode()
                x[
                    int.from_bytes(hashlib.blake2s(key, digest_size=4).digest(), "little") % SIZE
                ] += 1
    for n in (1, 2):
        for j in range(len(tokens) + 1 - n):
            key = ("w:" + " ".join(tokens[j : j + n])).encode()
            x[int.from_bytes(hashlib.blake2s(key, digest_size=4).digest(), "little") % SIZE] += 2
    if phrase:
        x /= max(1.0, float(np.linalg.norm(x)))
    x[SIZE + KINDS.index(source)] = 0.16
    return x


def network():
    return nn.Sequential(nn.Linear(SIZE + 3, 48), nn.GELU(), nn.Linear(48, len(LABELS)))


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(
        state["schema"] == SCHEMA and tuple(state["labels"]) == LABELS,
        "incompatible language checkpoint",
    )
    model = network()
    model.load_state_dict(state["model"])
    return model.eval()


def guard(text):
    if not words(text):
        return "What should happen to the interior?"
    if re.search(
        r"[\d°%]|\b(mm|cm|inch|inches|millimeters?|thicker|thinner|deeper|shallower|larger|smaller|wider|narrower)\b",
        text,
        re.I,
    ):
        return "Please separate sizing from the opening operation. Use the dimensional editor for measurements."
    # A request to preserve the exterior is compatible with every supported edit.
    s = re.sub(
        r"\b(?:do not|don't|never)\s+(?:change|touch|modify|alter|reshape)\s+(?:(?:the|its|shape|profile|curvature|of)\s+){0,6}(?:outside|exterior|outer)\b",
        " ",
        text.lower(),
    )
    if re.search(
        r"\b(no|not|never|unless|either|or|instead|except|maybe|possibly|without)\b|n't\b", s
    ):
        return "Which final interior do you intend, solid, open at the top with a floor, or open through the base?"
    if re.search(
        r"\b(fillet|chamfer|thread|engrave|rotate|mirror|pattern|translate|resize|smooth|paint|color)\b",
        s,
    ):
        return "Please handle other features separately. Which single interior change should I propose?"
    intents = [
        r"\b(solid|solidify|plug|fill)\b",
        r"\b(cup|pocket|blind)\b|\b(add|create|keep|insert)\b.{0,24}\b(base|floor|bottom)\b",
        r"\b(through|tube|pierce)\b|\b(remove|delete|cut out)\b.{0,12}\b(base|floor|bottom)\b",
    ]
    if sum(bool(re.search(pattern, s)) for pattern in intents) > 1:
        return "I see competing opening cues. Please describe one final opening state."
    return None


@torch.inference_mode()
def route(model, before, text, opening_scale=None):
    loft_module.validate(before)
    source = edit_cards_module.operation(before)
    x = torch.from_numpy(features(source, text))
    probs = model(x).softmax(0)
    check(torch.isfinite(probs).all().item(), "invalid prediction")
    scores, indices = probs.topk(2)
    predicted = LABELS[int(indices[0])]
    answer = dict(
        source=source,
        predicted=predicted,
        target=None,
        review_required=True,
        uncalibrated_scores=dict(zip(LABELS, probs.tolist(), strict=True)),
    )
    question = guard(text)
    if len(before["openings"]) > 1:
        question = (
            "Which opening should change? This editor currently supports only a single opening."
        )
    elif question is None:
        if (
            predicted == "ask"
            or float(scores[0]) < MIN_SCORE
            or float(scores[0] - scores[1]) < MIN_MARGIN
        ):
            question = "Should the result be solid, have a recessed opening with a floor, or have a through opening?"
        elif predicted == source:
            question = "The proposed opening type already exists. Which different operation or dimension did you intend?"
        else:
            answer["target"] = predicted
            if source == "solid" and opening_scale is None:
                question = "How large should the opening be? Supply a radial scale strictly between zero and one."
            elif opening_scale is not None and source != "solid":
                question = "This operation retains existing wall contours or removes the opening. Please omit the scale."
            elif opening_scale is not None:
                check(
                    type(opening_scale) in (float, int) and 0 < opening_scale < 1,
                    "invalid opening scale",
                )
                answer["opening_scale"] = opening_scale
    if question:
        return dict(answer, action="ask", question=question)
    return dict(answer, action="propose")


def revise(before, decision):
    check(
        decision["action"] == "propose"
        and decision["source"] == edit_cards_module.operation(before),
        "unresolved or stale proposal",
    )
    op = decision["target"]
    # On a generated concentric loft, continuing the proportional interior to
    # the bottom preserves its original ratio even if the exterior twists.
    if op == "through" and decision["source"] == "cavity":
        try:
            recipe = generated_edits_module.edit(before, floor_mm=0)
        except ValueError:
            recipe = edits_module.revise(before, op)
    else:
        recipe = edits_module.revise(before, op, decision.get("opening_scale"))
    check(edit_cards_module.operation(recipe) == op, "wrong reconstructed opening")
    return recipe


def execute(model, before, text, output, native=False, opening_scale=None):
    output = Path(output)
    check(not output.exists(), "choose a fresh output")
    answer = route(model, before, text, opening_scale)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        if answer["action"] == "ask":
            stage.mkdir(mode=0o700)
        else:
            recipe = revise(before, answer)
            answer["checks"] = loft_module.export(recipe, stage, native)
            answer["floor_mm"] = recipe["height_mm"] * recipe["levels"][recipe["floor_index"]]
            answer["placement_rule"] = (
                "Existing contours where available. A new floor uses the interior section nearest 12% height, inserting one for a two-level exterior."
            )
        write(stage / "before.json", before)
        write(stage / "decision.json", answer)
        stage.rename(output)
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--instruction", type=Path, required=True, help="Private UTF-8 text file")
    parser.add_argument("--opening-scale", type=float)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    before = json.loads(blob(a.recipe.parent, a.recipe.name, 1024**2), object_pairs_hook=unique)
    text = blob(a.instruction.parent, a.instruction.name, 4096).decode().strip()
    print(
        json.dumps(
            execute(load(a.weights), before, text, a.output, a.native, a.opening_scale), indent=2
        )
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "cards20": "edit_cards_module",
        "edit20": "edits_module",
        "generate20_edit": "generated_edits_module",
        "loft19": "loft_module",
    },
)
