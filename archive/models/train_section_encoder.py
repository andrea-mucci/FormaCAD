"""Train a shared reconstruction and conditional opening editor from scratch."""

import formacad.models.geometry as geometry_module
import argparse
import os
from pathlib import Path
import torch
from torch.nn import functional
import formacad.models.train_geometry as train_geometry_module
import formacad.models.train_language as train_language_module
import formacad.models.section_encoder as section_encoder_module
from formacad.data.sources import write
from formacad.data.mesh_io import check

TRAIN = {
    **train_language_module.TRAIN,
    "toggle": (
        "toggle the floor",
        "reverse the bottom state",
        "switch the base",
        "flip whether the passage has a floor",
        "swap the lower closure",
        "toggle between capped and open",
    ),
}
PROBES = {
    **train_language_module.PROBES,
    "toggle": (
        "switch the floor state",
        "flip the base",
        "toggle its lower closure",
        "reverse whether the opening has a bottom",
    ),
}


target = section_encoder_module.resolve


def bank():
    rows = [
        (prefix + phrase, k)
        for k, phrases in TRAIN.items()
        for phrase in phrases
        for prefix in ("", "please ", "can you ")
    ]
    tensors = torch.nn.utils.rnn.pad_sequence(
        [torch.from_numpy(section_encoder_module.encode(t)) for t, _ in rows], batch_first=True
    )
    intents = torch.tensor([section_encoder_module.INTENTS.index(k) for _, k in rows])
    actions = torch.tensor(
        [
            [section_encoder_module.LABELS.index(target(source, k)) for _, k in rows]
            for source in geometry_module.KINDS
        ]
    )
    return tensors, intents, actions


def fit(inputs, seed, steps):
    torch.manual_seed(seed)
    model = section_encoder_module.Model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    x, m, op, dims, shape = inputs
    words, intents, actions = bank()
    rng = torch.Generator().manual_seed(seed)
    for step in range(steps):
        i = torch.randint(len(x), (32,), generator=rng)
        j = torch.randint(len(words), (32,), generator=rng)
        logits, sizes, radii, action, intent = model(x[i], m[i], words[j])
        t = dims[i].float()
        loss = (
            functional.cross_entropy(logits, op[i])
            + 3 * ((sizes - t).abs() * (t > 0)).mean()
            + 9 * functional.l1_loss(radii, shape[i].float())
            + 0.45
            * functional.cross_entropy(
                action, actions[op[i], j], weight=torch.tensor([1.0, 1.0, 1.0, 0.35])
            )
            + 0.25 * functional.cross_entropy(intent, intents[j])
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 100 == 0:
            print(seed, step + 1, loss.item(), flush=True)
    return model.eval()


def train(inputs, output, seed, steps):
    check(not output.exists() and not output.with_suffix(".json").exists(), "choose fresh weights")
    model = fit(inputs, seed, steps)
    torch.save(
        dict(
            schema=section_encoder_module.SCHEMA,
            kinds=geometry_module.KINDS,
            intents=section_encoder_module.INTENTS,
            model=model.state_dict(),
        ),
        output,
    )
    write(
        output.with_suffix(".json"),
        dict(
            seed=seed,
            steps=steps,
            batch=32,
            sources=len(inputs[0]) // 3,
            parameters=sum(p.numel() for p in model.parameters()),
            training="Synthetic geometry and project-written instructions only",
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=540)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seeds", nargs="+", type=int, default=[2201, 2202, 2203])
    a = p.parse_args()
    check(10 <= a.count <= 4000 and a.count % 10 == 0 and 1 <= a.steps <= 5000, "invalid budget")
    check(
        len(set(a.seeds)) == len(a.seeds) and all(0 <= s < 2**31 for s in a.seeds), "invalid seeds"
    )
    torch.set_num_threads(1)
    os.umask(0o077)
    a.output.mkdir(parents=True)
    inputs = train_geometry_module.dataset(a.count)
    for i, seed in enumerate(a.seeds):
        train(inputs, a.output / ("model.pt" if i == 0 else f"seed-{seed}.pt"), seed, a.steps)


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "geo": "train_geometry_module",
        "language": "train_language_module",
        "u": "section_encoder_module",
    },
)
