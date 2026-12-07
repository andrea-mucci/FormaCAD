"""Freeze additional creator groups and evaluate unchanged private section heads."""

from pathlib import Path
import json
import os

import numpy as np
import torch

from formacad.data.private_io import private_output
from formacad.eval import real, section_balance
from formacad.eval.real import require
from formacad.models import metric_encoder, section_residual


def select_extra(rows, training, standing):
    panel = real.frozen(standing)
    exposed = {row["key"] for row in panel}
    for path in training:
        data = real.read(path)
        if "groups" in data:
            exposed.update(data["test_meshes"])
        if "releases" in data:
            exposed.update(row["key"] for row in data["releases"]["evaluation"]["rows"])
    inventory = {real.key(row): row for row in rows}
    require(exposed <= inventory.keys())
    names = real.creator_groups(rows)
    blocked = set()
    groups = set()
    for key in exposed:
        row = inventory[key]
        blocked.update(real.identity(row))
        groups.add(real.order(names[real.creator_keys(row)[0]]))
    _, counts = real.select(rows)
    candidates, _ = real.select(rows, size=counts["eligible"])
    result = []
    for group, row in candidates:
        if group in groups or blocked & real.identity(row):
            continue
        provenance = row["provenance"]
        if provenance["rights"].get("local_evaluation") != "allow":
            continue
        groups.add(group)
        blocked.update(real.identity(row))
        result.append(dict(group=group, key=real.key(row), root=row["root"], source=provenance))
    require(len(result) >= 2)
    return result


def freeze(index_list, training, standing, output):
    private_output(output)
    section_balance.release(index_list, training, standing)
    rows, _ = real.inventory(index_list)
    panel = select_extra(rows, training, standing)
    path = output / "extension.json"
    real.write(
        path, dict(private=True, standing=real.file_hash(standing / "panel.json"), panel=panel)
    )
    (output / "extension.sha256").write_text(real.file_hash(path))
    return dict(attempts=len(panel))


def restore(study, parents, training, standing, device):
    evidence = real.read(study / "evidence.json")
    require(
        evidence["private"] is True
        and evidence["weight_release"] == evidence["redistribution"] == "deny"
    )
    require(evidence["parents"] == list(map(real.file_hash, parents)))
    require(evidence["training"] == list(map(real.file_hash, training)))
    require(evidence["panel"] == real.file_hash(standing / "panel.json"))
    summary = real.read(study / "summary.json")
    for name in ("validation", "standing"):
        real.same_report(summary[name], section_balance.summary(**evidence[name]))
    cutoffs = summary["thresholds"]
    require(
        len(cutoffs) == 2
        and all(cut in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7) for cut in cutoffs)
    )
    models = []
    hashes = []
    for seed, cutoff in zip(section_balance.SEEDS, cutoffs, strict=True):
        heads = {"threshold": cutoff}
        for arm in ("uniform", "balanced"):
            path = study / f"{seed}-{arm}.pt"
            hashes.append(real.file_hash(path))
            require(hashes[-1] == evidence["weights"][len(hashes) - 1])
            data = torch.load(path, map_location="cpu", weights_only=True)
            require(
                data["private"] is True
                and data["weight_release"] == data["redistribution"] == "deny"
            )
            require(data["seed"] == seed and data["arm"] == arm)
            net = section_residual.Residual()
            net.load_state_dict(data["weights"])
            heads[arm] = net.to(device).eval()
        models.append(heads)
    require(hashes == evidence["weights"])
    return models


def checked_panel(index_list, training, standing, extension):
    snapshot = extension / "extension.json"
    require(real.file_hash(snapshot) == (extension / "extension.sha256").read_text())
    selection = real.read(snapshot)
    require(
        selection["private"] is True
        and selection["standing"] == real.file_hash(standing / "panel.json")
    )
    found, _ = section_balance.release(index_list, training, standing)
    rows, _ = real.inventory(index_list)
    panel = select_extra(rows, training, standing)
    require(panel == selection["panel"])
    grids = {row["grid"] for _, _, row in found}
    return snapshot, panel, grids


def evaluate(index_list, training, standing, output, extension, study, parents, device):
    private_output(output)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    snapshot, panel, grids = checked_panel(index_list, training, standing, extension)
    models = restore(study, parents, training, standing, device)
    fields = [metric_encoder.load(path).field.to(device).eval() for path in parents]
    groups = []
    records = []
    captures = []
    for index, row in enumerate(panel):
        groups.append(row["group"])
        path = output / f"{index}.npz"
        sha = real.prepare_one((path, row))
        captures.append(sha)
        case = None
        if sha:
            with np.load(path, allow_pickle=False) as data:
                require(real.digest(np.packbits(data["truth"]).tobytes()) not in grids)
                case = section_balance.encode(fields, real.features((row, dict(data))), device)
        records.append(section_balance.measure(models, case))
    report = section_balance.summary(groups, records)
    real.write(
        output / "evidence.json",
        dict(
            private=True,
            panel=real.file_hash(snapshot),
            study=real.file_hash(study / "evidence.json"),
            summary=real.file_hash(study / "summary.json"),
            groups=groups,
            records=records,
            captures=captures,
        ),
    )
    real.write(output / "summary.json", report)
    return report


def verify(index_list, training, standing, extension, study, parents, results):
    """Check retained release, checkpoint and capture bindings. Does not repeat inference."""
    snapshot, panel, _ = checked_panel(index_list, training, standing, extension)
    restore(study, parents, training, standing, "cpu")
    evidence = real.read(results / "evidence.json")
    require(evidence["private"] is True and evidence["panel"] == real.file_hash(snapshot))
    require(evidence["study"] == real.file_hash(study / "evidence.json"))
    require(evidence["summary"] == real.file_hash(study / "summary.json"))
    require(evidence["groups"] == [row["group"] for row in panel])
    for index, (sha, record) in enumerate(
        zip(evidence["captures"], evidence["records"], strict=True)
    ):
        require((sha is None) == (record is None))
        if sha is not None:
            require(sha == real.file_hash(results / f"{index}.npz"))
    report = section_balance.summary(evidence["groups"], evidence["records"])
    real.same_report(real.read(results / "summary.json"), report)
    return dict(verified=True, attempts=report["attempts"], missing=report["missing"])


def main(argv=None):
    parser = real.Parser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for action in (freeze, evaluate, verify):
        command = commands.add_parser(action.__name__)
        command.set_defaults(action=action)
        for arg in ("index-list", "standing", "results" if action == verify else "output"):
            command.add_argument("--" + arg, type=Path, required=True)
        command.add_argument("--training", nargs="+", type=Path, required=True)
        if action != freeze:
            command.add_argument("--parents", nargs=2, type=Path, required=True)
            command.add_argument("--extension", type=Path, required=True)
            command.add_argument("--study", type=Path, required=True)
        if action == evaluate:
            command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        with real.quiet():
            result = action(**args)
        print(json.dumps(result, allow_nan=False))
    except Exception:
        parser.exit(1, "Extension refused. Check local inputs and frozen evidence.\n")


if __name__ == "__main__":
    main()
