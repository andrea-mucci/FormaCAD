"""Generate, correct and rank editable lofts from registered observations."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import correct22, geometry21, loft19, organic16 as o, quality21 as quality, unified22
from .organic16_mesh import check
from .unified19_data import read


def initial(model, arrays):
    """Keep a valid network proposal when the observed contour fit is infeasible."""
    try:
        recipe, report = unified22.generate(model, arrays)
        return recipe, dict(report, raw_fallback=False)
    except ValueError as exc:
        recipe, report = unified22.generate(model, arrays, refine=False)
        return recipe, dict(report, raw_fallback=True, refinement_failure=str(exc)[:180])


def decide(estimator, candidates, threshold=quality.THRESHOLD):
    # The frozen Gen-21 estimator is transferred to a new candidate distribution.
    # Explicitly filter the input so offline measurements cannot influence ranking.
    values = [
        dict(name=k, features=v["features"]) for k, v in candidates.items() if "features" in v
    ]
    result = quality.choose(estimator, values, threshold)
    result.update(
        scope="Transferred Gen-21 overlap estimate. Review dimensions and openings. Candidate folders are diagnostic even when the decision is to ask.",
        candidates=candidates,
    )
    return result


def build(
    arrays,
    paths,
    output,
    threshold=quality.THRESHOLD,
    native=False,
    *,
    instruction=None,
    opening_scale=None,
    agree=(),
    fallback=None,
    topology=None,
    shared24=False,
):
    check(not output.exists(), "choose a fresh output")
    check(0 <= threshold <= 1, "invalid review threshold")
    check(opening_scale is None or instruction is not None, "opening scale requires an instruction")
    check(not agree or instruction is not None, "agreement requires an instruction")
    estimator = read(paths["quality"])
    loader = unified22.load
    if shared24:
        from . import unified24, generate24

        check(topology is None, "shared model already supplies topology")
        loader = unified24.load
    model = loader(paths["unified"])
    correction = correct22.load(paths["correction"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir(mode=0o700)
        rows, meshes, recipes = {}, {}, {}
        names = ["unified", "corrected"]
        if fallback is not None:
            fallback_hash = o.digest(fallback.read_bytes())
            check(
                fallback_hash == estimator["checkpoints"]["small"],
                "fallback differs from calibrated compact model",
            )
            compact = geometry21.load(fallback)
            names.append("compact")
        for name in names:
            row = rows[name] = {}
            try:
                if name == "unified":
                    recipe, report = initial(model, arrays)
                elif name == "compact":
                    recipe, report = geometry21.generate(compact, arrays)
                else:
                    check("unified" in recipes, "no initial recipe")
                    recipe, report = correct22.correct(correction, arrays, recipes["unified"])
                row["prediction"] = report
                recipes[name] = recipe
                if name == "corrected" and recipe == recipes["unified"] and "unified" in meshes:
                    row["same_as"] = "unified"
                    mesh = meshes["unified"]
                else:
                    try:
                        mesh = quality.inspect_candidate(recipe, stage / name)
                    except OSError:
                        raise
                    except Exception as exc:
                        # Native OCCT exceptions have several unrelated base classes.
                        raise ValueError(f"STEP validation failed ({type(exc).__name__})") from exc
                row["step_reopened"] = True
                meshes[name] = mesh
                row["features"] = quality.features(arrays, mesh)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                row["failure"] = str(exc)[:200]
        result = decide(estimator, rows, threshold)
        result["checkpoints"] = quality.digest_paths(paths)
        if fallback is not None:
            result["compact_sha256"] = fallback_hash
        if agree:
            hashes = [o.digest(f.read_bytes()) for f in agree]
            check(
                len(set([result["checkpoints"]["unified"], *hashes])) == len(hashes) + 1,
                "duplicate agreement checkpoint",
            )
            result["agreement_checkpoints"] = hashes
        if result["action"] == "propose":
            selected = recipes[result["candidate"]]
            o.write(stage / "recipe.json", selected)
            if instruction is not None:
                # Score only the reconstructed source against its observations.
                # An intentional edit may decrease agreement with that source.
                result["edit"] = unified22.execute(
                    model,
                    arrays,
                    stage / "edit",
                    agree=[loader(f) for f in agree],
                    before=selected,
                    text=instruction,
                    opening_scale=opening_scale,
                    native=native,
                )
            elif native:
                loft19.export(selected, stage / "native", native=True)
        elif instruction is not None:
            result["edit"] = dict(action="defer", reason="Resolve reconstruction before editing.")
        if shared24:
            # Keep section CAD separate. The quality regressor was calibrated on lofts.
            profile = unified24.predict_registered(model, arrays)
            result["section_candidate"], _ = generate24.generate(
                arrays, profile, stage / "sections"
            )
            result["section_scope"] = (
                "Independent source reconstruction for review only. The ranking and any requested edit apply only to the loft."
            )
        if topology is not None:
            from .observations23 import review

            result["topology_review"] = review(topology, arrays, recipes.get(result["candidate"]))
            result["topology_sha256"] = o.digest(topology.read_bytes())
        o.write(stage / "decision.json", result)
        stage.rename(output)
    return result, meshes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    for k in ("unified", "correction", "quality", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threshold", type=float, default=quality.THRESHOLD)
    p.add_argument("--native", action="store_true")
    p.add_argument("--instruction", type=Path)
    p.add_argument("--opening-scale", type=float)
    p.add_argument("--agree", type=Path, nargs="+", default=[])
    p.add_argument("--fallback", type=Path)
    p.add_argument("--topology", type=Path, help="Optional section review, advisory only")
    p.add_argument(
        "--shared24",
        action="store_true",
        help="Use Gen-24 weights and also generate a separate section candidate",
    )
    a = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    with np.load(a.input, allow_pickle=False) as data:
        result, _ = build(
            dict(data),
            dict(unified=a.unified, correction=a.correction, quality=a.quality),
            a.output,
            a.threshold,
            a.native,
            instruction=o.blob(a.instruction.parent, a.instruction.name, 4096).decode().strip()
            if a.instruction
            else None,
            opening_scale=a.opening_scale,
            agree=a.agree,
            fallback=a.fallback,
            topology=a.topology,
            shared24=a.shared24,
        )
    print(json.dumps(result, indent=2))
