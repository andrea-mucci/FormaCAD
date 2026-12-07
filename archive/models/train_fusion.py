"""Train and compare matched spatial fusion models on private screened captures."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

import formacad.models.edit_field as edit_field_module
import formacad.models.train_edit_field as train_edit_field_module
import formacad.models.fusion as fusion_module
import formacad.data.fusion_examples as fusion_examples_module
import formacad.data.sources as sources_module
import formacad.models.tool_segmentation as tool_segmentation_module
from formacad.data.mesh_io import check
from formacad.data.fusion_intake import betti as signature

SEEDS = (3801, 3802, 3803)


def validate(groups):
    rows = [r for items in groups.values() for r in items]
    check(
        all(groups.values())
        and rows
        and all(len({r[k] for r in rows}) == len(rows) for k in ("key", "grid")),
        "empty group or duplicate geometry",
    )


def prior(study, seed, manifest):
    summary = tool_segmentation_module.read(study / "summary.json")
    path = study / f"{seed - 100}.pt"
    digest = sources_module.digest(path.read_bytes())
    check(summary["weights"][str(seed - 100)] == digest, "changed prior")
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(
        state["seed"] == seed - 100
        and all(
            set(state[k]) <= set(manifest[k]) and state[k] == summary[k]
            for k in ("training_indexes", "training_meshes", "protected_indexes", "test_meshes")
        )
        and state["redistribution"] == state["weight_release"] == "deny",
        "inconsistent prior lineage",
    )
    return edit_field_module.load(path), digest


class Bank:
    """Keep the two point sets and three independent ray fields once per design."""

    def __init__(self, cache, rows, device):
        self.points = torch.empty((len(rows), 2, 32768, 25), device=device)
        self.rays = torch.empty((len(rows), 32768, 3, 3), device=device)
        self.truth = torch.empty((len(rows), 32, 32, 32), device=device)
        self.keep = torch.as_tensor(fusion_examples_module.KEEP, device=device)
        for i, row in enumerate(rows):
            a = fusion_examples_module.read(cache, row)
            for j, k in enumerate(("clean", "noisy")):
                self.points[i, j] = torch.from_numpy(a[k])
            self.rays[i] = torch.from_numpy(a["rays"])
            self.truth[i] = torch.from_numpy(a["truth"])

    def batch(self, index, condition):
        keep = self.keep[condition]
        p = self.points[index, (condition != 0).long()]
        rays = torch.where(keep[:, None, :, None], self.rays[index], 5.0)
        direct = rays[:, :, :, 0]
        mask = keep[:, None].expand(-1, 32768, -1).float()
        x = torch.cat(
            [
                p[:, :, :13],
                (direct >= 0).all(2, True),
                direct.abs().amin(2, True),
                rays.sort(2).values.flatten(2),
                p[:, :, 13:],
                mask.mean(2, True),
                rays.flatten(2),
                mask,
            ],
            2,
        )
        return x, self.truth[index]


def fit(bank, nreal, base, seed, topology, steps):
    torch.manual_seed(seed)
    device = bank.truth.device
    net = fusion_module.Fusion()
    net.prior.load_state_dict(base.state_dict())
    net.to(device)
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00025)
    # Paired seeds see the same designs and missing cameras in both objectives.
    indices = torch.cat(
        [torch.randint(nreal, (steps, 2)), torch.randint(nreal, len(bank.truth), (steps, 2))], 1
    ).to(device)
    conditions = torch.randint(6, (steps, 4)).to(device)
    losses = []
    for i in range(steps):
        x, y = bank.batch(indices[i], conditions[i])
        opt.zero_grad()
        loss = fusion_module.objective(net(x), y, topology)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        losses.append(loss.detach())
        if (i + 1) % 100 == 0:
            print(seed, topology, i + 1, float(torch.stack(losses[-100:]).mean()), flush=True)
    return net.cpu().eval(), torch.stack(losses).cpu().tolist()


def metrics(pred, truth):
    a, b = signature(pred), signature(truth)
    return dict(
        **train_edit_field_module.metrics(pred, truth),
        betti_exact=int(a == b),
        tunnels_exact=int(a[1] == b[1]),
        cavities_exact=int(a[2] == b[2]),
    )


@torch.inference_mode()
def score(cache, groups, output, seed, device, *, fields=None):
    nets = {
        k: fusion_module.load(output / f"{seed}-{k}.pt").to(device) for k in ("topology", "plain")
    }
    digest = sources_module.digest((output / f"{seed}-topology.pt").read_bytes())
    results = []
    for group, rows in groups.items():
        for index, row in enumerate(rows):
            a = fusion_examples_module.read(cache, row)
            for j, condition in enumerate(fusion_examples_module.CONDITIONS):
                x = torch.from_numpy(fusion_examples_module.view(a, condition))[None].to(device)
                probs = {k: m(x) for k, m in nets.items()}
                probs["prior"] = nets["topology"].prior(x[:, :, :37]).reshape(1, 32, 32, 32)
                probs["bypass_attention"] = nets["topology"](x, attention=False)
                for name, logits in probs.items():
                    p = logits.sigmoid()[0].cpu().numpy()
                    check(np.isfinite(p).all(), "nonfinite field")
                    results.append(
                        dict(
                            group=group,
                            key=row["key"],
                            condition=condition,
                            method=name,
                            seed=seed,
                            **metrics(p >= 0.5, a["truth"]),
                        )
                    )
                    if name == "topology" and seed == SEEDS[0] and group != "generated_test":
                        folder = (
                            (fields or output) / "fields" / group / condition / f"case-{index:03d}"
                        )
                        folder.mkdir(parents=True)
                        (folder / "mesh.txt").write_text(row["key"] + "\n")
                        fusion_module.archive(
                            folder / "field.npz",
                            p,
                            a["center"],
                            a["span"],
                            fusion_examples_module.KEEP[j],
                            digest,
                        )
        print("scored", seed, group, flush=True)
    return results


def aggregate(rows):
    groups = {}
    for r in rows:
        group = "synthetic" if r["group"] == "generated_test" else "real"
        condition = "single" if r["condition"] in ("x", "y", "z") else r["condition"]
        for key in (group, r["group"]):
            for view in (condition, "all"):
                groups.setdefault((key, view, r["method"]), []).append(r)
    result = {}
    for (group, view, method), items in groups.items():
        result.setdefault(group, {}).setdefault(view, {})[method] = {
            k: float(np.mean([r[k] for r in items]))
            for k in items[0]
            if k not in {"key", "group", "condition", "method", "seed"}
        }
    return result


def run(dataset, study, output, device, steps=700):
    manifest = tool_segmentation_module.read(dataset / "manifest.json")
    groups = manifest["groups"].copy()
    validate(groups)
    real = groups.pop("train")
    synthetic = groups.pop("generated_train")
    check(
        manifest["private"] is True
        and manifest["license"] == "CC BY-SA 4.0"
        and manifest["redistribution"] == manifest["weight_release"] == "deny"
        and [r["key"] for r in real] == manifest["training_meshes"]
        and {r["key"] for k, rows in groups.items() if k != "generated_test" for r in rows}
        == set(manifest["test_meshes"])
        and steps > 0,
        "inconsistent manifest",
    )
    output.mkdir(parents=True)
    cache = dataset / "cache"
    bank = Bank(cache, real + synthetic, device)
    model = fusion_module.Fusion()
    meta = dict(
        schema=fusion_module.SCHEMA,
        private=True,
        weight_release="deny",
        redistribution="deny",
        license=manifest["license"],
        training_indexes=manifest["training_indexes"],
        protected_indexes=manifest["protected_indexes"],
        training_meshes=manifest["training_meshes"],
        test_meshes=manifest["test_meshes"],
        dataset=sources_module.digest((dataset / "manifest.json").read_bytes()),
        steps=steps,
        device=device,
        synthetic=len(synthetic),
        real=len(real),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    scores = []
    runs = []
    for seed in SEEDS:
        base, digest = prior(study, seed, manifest)
        for method in ("topology", "plain"):
            start = time.monotonic()
            net, loss = fit(bank, len(real), base, seed, method == "topology", steps)
            path = output / f"{seed}-{method}.pt"
            torch.save(
                dict(**meta, model=net.state_dict(), prior=digest, seed=seed, method=method), path
            )
            runs.append(
                dict(
                    seed=seed,
                    method=method,
                    seconds=time.monotonic() - start,
                    weights=sources_module.digest(path.read_bytes()),
                    loss=loss,
                )
            )
        scores.extend(score(cache, groups, output, seed, device))
        sources_module.write(
            output / f"{seed}.json",
            dict(**meta, runs=runs, results=scores, means=aggregate(scores)),
        )
    sources_module.write(
        output / "summary.json", dict(**meta, runs=runs, results=scores, means=aggregate(scores))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=700)
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "field37": "edit_field_module",
        "old": "train_edit_field_module",
        "f": "fusion_module",
        "d": "fusion_examples_module",
        "o": "sources_module",
        "s": "tool_segmentation_module",
    },
)
