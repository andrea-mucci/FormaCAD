"""Shared geometry and instruction transformer for editable upright lofts."""

import formacad.models.edit_generator as edit_generator_module
import hashlib
import numpy as np
import torch
from torch import nn
import formacad.models.geometry as geometry_module
import formacad.models.language as language_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.unified22.v1"
WORDS = 40
WIDTH = 384
INTENTS = (*language_module.LABELS, "toggle")
LABELS = language_module.LABELS


def encode(text):
    words = language_module.words(text)
    check(0 < len(words) <= WORDS, "supply a short opening instruction")
    out = np.zeros((len(words), WIDTH), np.float32)
    for i, w in enumerate(words):
        padded = "^" + w + "$"
        for n in (3, 4):
            for j in range(len(padded) - n + 1):
                key = padded[j : j + n].encode()
                out[
                    i,
                    int.from_bytes(hashlib.blake2s(key, digest_size=4).digest(), "little") % WIDTH,
                ] += 1
        out[i] /= max(np.linalg.norm(out[i]), 1)
    return out


class Model(geometry_module.Model):
    def __init__(self):
        super().__init__("small")
        self.size = "unified22"
        w = self.cls.shape[-1]
        self.text = nn.Linear(WIDTH, w)
        self.offset = nn.Parameter(torch.randn(1, WORDS, w) * 0.04)
        self.query = nn.Parameter(torch.randn(1, 1, w) * 0.04)
        self.action = nn.Linear(w, len(LABELS))
        self.intent = nn.Linear(w, len(INTENTS))

    def forward(self, x, present, words=None):
        # Reuse the same attention weights for both passes. Instructions can
        # attend to observed geometry but cannot change the inferred original.
        b = len(x)
        valid = present.repeat_interleave(5, dim=1)
        x = torch.where(present[:, :, None, None], x, 0.0)
        tokens = self.project(x.flatten(1, 2)) + self.position
        pad = torch.cat([torch.zeros_like(valid[:, :1]), ~valid], 1)
        y = self.norm(
            self.encoder(
                torch.cat((self.cls.expand(b, -1, -1), tokens), 1), src_key_padding_mask=pad
            )
        )
        weights = present[:, :, None, None] / present.sum(1).clamp_min(1)[:, None, None, None]
        rings = (weights * y[:, 1:].reshape(b, 2, 5, -1)).sum(1)
        anchor = (weights * x[:, :, :, : edit_generator_module.N]).sum(1)
        outline = (anchor + 0.4 * self.outline(rings).tanh()).clamp(0.1, 1.6)
        geometry = (self.op(y[:, 0]), self.sizes(y[:, 0]).sigmoid(), outline)
        if words is None:
            return geometry
        language = self.text(words) + self.offset[:, : words.shape[1]]
        mask = torch.cat((pad[:, :1], pad, ~words.ne(0).any(-1)), 1)
        combined = torch.cat((self.query.expand(b, -1, -1), y, language), 1)
        z = self.norm(self.encoder(combined, src_key_padding_mask=mask)[:, 0])
        return (*geometry, self.action(z), self.intent(z))


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(
        state.get("schema") == SCHEMA
        and state.get("kinds") == geometry_module.KINDS
        and state.get("intents") == INTENTS,
        "invalid unified checkpoint",
    )
    model = Model()
    model.load_state_dict(state["model"])
    return model.eval()


def generate(model, arrays, modalities=("points", "views"), refine=True):
    return geometry_module.generate(model, arrays, modalities, refine)


def resolve(source, intent):
    if source.startswith("double"):
        return "ask"
    if intent == "toggle":
        return {"solid": "ask", "through": "cavity", "cavity": "through"}[source]
    return "ask" if source == intent else intent


def decide(before, text, probs, opening_scale=None):
    import formacad.kernel.loft as loft_module

    loft_module.validate(before)
    return _decide_validated(before, text, probs, opening_scale)


def _decide_validated(before, text, probs, opening_scale=None):
    import formacad.data.edit_cards as edit_cards_module

    source = edit_cards_module.operation(before)
    op, action, intent = probs
    for values in probs:
        check(torch.isfinite(values).all().item(), "invalid prediction")
    guessed = geometry_module.KINDS[int(op.argmax())]
    predicted = LABELS[int(action.argmax())]
    request = INTENTS[int(intent.argmax())]
    answer = dict(
        source=source,
        observed=guessed,
        predicted=predicted,
        intent=request,
        target=None,
        review_required=True,
        uncalibrated_scores=dict(zip(LABELS, action.tolist(), strict=True)),
    )
    question = language_module.guard(text)

    def uncertain(v):
        a, b = v.topk(2).values.tolist()
        return a < language_module.MIN_SCORE or a - b < language_module.MIN_MARGIN

    if len(before["openings"]) > 1:
        question = "Which opening should change? This editor can revise one opening on a single-opening part."
    elif guessed != source or uncertain(op):
        question = "Can you confirm that the observations match the current recipe and show its opening and base?"
    elif not question:
        if (
            predicted == "ask"
            or predicted != resolve(source, request)
            or uncertain(action)
            or uncertain(intent)
        ):
            question = "What final interior do you want, solid, recessed with a floor, or open through the base?"
        else:
            answer["target"] = predicted
            if source == "solid" and opening_scale is None:
                question = "What radial scale between zero and one should the new opening use?"
            elif opening_scale is not None:
                if source != "solid":
                    question = (
                        "This operation uses the existing opening. Can you omit the radial scale?"
                    )
                else:
                    check(
                        type(opening_scale) in (float, int) and 0 < opening_scale < 1,
                        "invalid opening scale",
                    )
                    answer["opening_scale"] = opening_scale
    if question:
        return dict(answer, action="ask", question=question)
    return dict(answer, action="propose")


def consensus(votes):
    """Only a unanimous, independently guarded proposal may reach the editor."""
    check(bool(votes), "empty vote")
    if len(votes) == 1:
        return votes[0]
    first = votes[0]
    fields = ("source", "action", "target", "opening_scale", "question")
    match = all(all(v.get(k) == first.get(k) for k in fields) for v in votes[1:])
    result = dict(first, unanimous=match, votes=votes)
    if not match:
        result.pop("opening_scale", None)
        result.update(
            action="ask",
            target=None,
            question="The models disagree or need more information. Which final interior should the part have?",
        )
    return result


@torch.inference_mode()
def route(
    model, arrays, before, text, opening_scale=None, modalities=("points", "views"), agree=()
):
    x, m, _ = geometry_module.observe(arrays, modalities)
    inputs = (
        torch.from_numpy(x[None]),
        torch.from_numpy(m[None]),
        torch.from_numpy(encode(text)[None]),
    )
    models = (model, *agree)
    check(len(set(map(id, models))) == len(models), "supply distinct models")
    votes = []
    for member in models:
        logits, _, _, action, intent = member(*inputs)
        votes.append(
            decide(before, text, [t[0].softmax(0) for t in (logits, action, intent)], opening_scale)
        )
    return consensus(votes)


def execute(
    model,
    arrays,
    output,
    *,
    before=None,
    text=None,
    opening_scale=None,
    modalities=("points", "views"),
    native=False,
    refine=True,
    agree=(),
):
    import tempfile
    from pathlib import Path
    import formacad.kernel.loft as loft_module
    from formacad.data.sources import write

    output = Path(output)
    check(not output.exists(), "choose a fresh output")
    check(
        text is not None or (before is None and opening_scale is None and not agree),
        "edits require an instruction",
    )
    prediction = None
    if before is None:
        before, prediction = generate(model, arrays, modalities, refine)
    decision = dict(action="propose", review_required=True)
    recipe = before
    if text is not None:
        decision = route(model, arrays, before, text, opening_scale, modalities, agree=agree)
        if decision["action"] == "propose":
            recipe = language_module.revise(before, decision)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        if decision["action"] == "propose":
            decision["checks"] = loft_module.export(recipe, stage, native)
        else:
            stage.mkdir(mode=0o700)
        if prediction is not None:
            write(stage / "prediction.json", prediction)
        if text is not None:
            write(stage / "before.json", before)
        write(stage / "decision.json", decision)
        stage.rename(output)
    return decision


def main():
    import argparse
    import json
    import os
    from pathlib import Path
    from formacad.data.sources import blob, unique

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    for name in ("weights", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--agree",
        type=Path,
        nargs="+",
        default=[],
        help="Additional independently fitted checkpoints that must agree on the edit",
    )
    p.add_argument("--instruction", type=Path)
    p.add_argument("--recipe", type=Path)
    p.add_argument("--opening-scale", type=float)
    p.add_argument(
        "--modalities", nargs="+", choices=("points", "views"), default=["points", "views"]
    )
    p.add_argument("--native", action="store_true")
    p.add_argument("--network-only", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    text = (
        blob(a.instruction.parent, a.instruction.name, 4096).decode().strip()
        if a.instruction
        else None
    )
    before = (
        json.loads(blob(a.recipe.parent, a.recipe.name, 2 * 1024**2), object_pairs_hook=unique)
        if a.recipe
        else None
    )
    paths = [a.weights, *a.agree]
    check(len({p.resolve() for p in paths}) == len(paths), "supply distinct checkpoints")
    with np.load(a.input, allow_pickle=False) as data:
        decision = execute(
            load(a.weights),
            dict(data),
            a.output,
            before=before,
            text=text,
            opening_scale=a.opening_scale,
            modalities=a.modalities,
            native=a.native,
            refine=not a.network_only,
            agree=[load(path) for path in a.agree],
        )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"g": "geometry_module", "lang": "language_module"})
