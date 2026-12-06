"""Refine a Gen-32 proposal from registered rays, optionally with measured sections."""

import argparse
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

import formacad.kernel.cuts as cuts_module
import formacad.solvers.profile_edits as profile_edits_module
import formacad.cli.tube_generation as tube_generation_module
import formacad.cli.hull_generation as hull_generation_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.cut_sections as cut_sections_module
import formacad.kernel.sections as sections_module
from formacad.cli.occupancy_generation import read
from formacad.data.mesh_io import check, depth_views, read_mesh, targets

ROTATION = Rotation.from_euler("xyz", [31, 37, 23], degrees=True).as_matrix()


def render(arrays, tri, oblique=False):
    xyz = tri - arrays["center_mm"]
    extent = 62 * float(arrays["pitch_mm"])
    if oblique:
        xyz = xyz @ ROTATION.T
        extent *= np.sqrt(3)
    return depth_views(xyz, dict(center_mm=[0] * 3, extent_mm=[extent] * 3))[:2]


def observe(tri, arrays):
    # Acquisition only. Neither the triangle soup nor reference scores enter select().
    extra = dict(
        views=[
            render(arrays, sign * (tri - arrays["center_mm"]) + arrays["center_mm"], True)
            for sign in (1, -1)
        ]
    )
    try:
        extra["sections"] = cut_sections_module.observe(tri)
    except ValueError as exc:
        extra["reason"] = str(exc)
    return extra


def errors(measured, predicted, scale):
    d, m = measured
    v, n = predicted
    check(
        m.shape == d.shape == (3, 64, 64)
        and m.dtype == bool
        and m.any((1, 2)).all()
        and np.isfinite(d[m]).all(),
        "invalid depth maps",
    )
    common = m & n
    union = (m | n).sum((1, 2))
    mismatch = (m ^ n).sum((1, 2))
    delta = np.where(common, np.abs(d - v) / scale, 0).sum((1, 2))
    return ((mismatch + delta) / union).tolist()


def assess(arrays, tri, extra=None):
    span = observations_module.frame(arrays)[-1]
    support = channel_repair_module.support(arrays["points_mm"], arrays["normals"], span, tri)
    scale = 62 * float(arrays["pitch_mm"])
    views = errors((arrays["depth_mm"], arrays["mask"]), render(arrays, tri), scale)
    if extra is not None:
        for sign, observed in zip((1, -1), extra["views"], strict=True):
            reflected = sign * (tri - arrays["center_mm"]) + arrays["center_mm"]
            views.extend(errors(observed, render(arrays, reflected, True), scale))
    return dict(
        views=views,
        support=support,
        loss=float(np.mean(views) + support["error"]),
        eligible=bool(
            max(views) < 0.16
            and np.mean(views) < 0.07
            and support["accepted"]
            and min(support["observed"], support["supported"]) >= 0.91
        ),
    )


def improves(candidate, prior):
    if not candidate.get("eligible"):
        return False
    if prior is None:
        return True
    return (
        candidate["loss"] < 0.95 * prior["loss"]
        and max(np.subtract(candidate["views"], prior["views"])) <= 0.025
        and candidate["support"]["error"] <= prior["support"]["error"] + 0.005
    )


def select(arrays, prior, output, extra=None):
    """Run once for the original inputs. Pass its output as prior for the extra-input arm."""
    observations_module.frame(arrays)
    check(not output.exists(), "choose fresh output")
    output.parent.mkdir(parents=True, exist_ok=True)
    present = prior is not None and read(prior / "decision.json")["candidate"] is not None
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        comparisons = {}
        winner = None
        if present:
            tri = loft_scores_module.triangles(channel_repair_module.reopen(prior / "part.step"))
            comparisons["prior"] = assess(arrays, tri, extra)
            winner = "prior"
        name = "cuts" if extra is None else "sections"
        try:
            if extra is None:
                check(present, "no solid to correct")
                cuts = list(cuts_module.openings(arrays, render(arrays, tri)[1]))
                check(cuts, "no resolved missing opening")
                recipe = dict(
                    schema=cuts_module.SCHEMA, base=read(prior / "recipe.json"), cuts=cuts
                )
            else:
                check("sections" in extra, extra.get("reason", "missing sections"))
                recipe = cut_sections_module.infer(extra["sections"])
            shape = cuts_module.rebuild(recipe, stage / "part.step")
            comparisons[name] = assess(arrays, loft_scores_module.triangles(shape), extra)
            if improves(comparisons[name], comparisons.get("prior")):
                winner = name
                sources_module.write(stage / "recipe.json", recipe)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            comparisons[name] = dict(eligible=False, reason=str(exc))
        if winner != name:
            (stage / "part.step").unlink(missing_ok=True)
        if present:
            dest = stage if winner == "prior" else stage / "previous"
            dest.mkdir(exist_ok=True)
            for file in ("part.step", "recipe.json"):
                shutil.copyfile(prior / file, dest / file)
            shutil.copyfile(prior / "decision.json", dest / "prior-decision.json")
        decision = dict(
            candidate=winner,
            comparisons=comparisons,
            extra_observations=extra is not None,
            action="inspect_topology" if winner else "request_more_observations",
            review_required=True,
        )
        if winner:
            decision["tunnels"] = sections_module.genus(
                channel_repair_module.reopen(stage / "part.step")
            )
        sources_module.write(stage / "decision.json", decision)
        stage.rename(output)
    return decision


def edit(source, text, output):
    return profile_edits_module.edit(
        source, text, output, propose_fn=cuts_module.propose, rebuild_fn=cuts_module.rebuild
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("recover", "generate", "refine", "edit", "rebuild"):
        cmd = sub.add_parser(name)
        cmd.add_argument("source", type=Path)
        if name == "generate":
            hull_generation_module.options(cmd)
        else:
            cmd.add_argument("--output", type=Path, required=True)
        if name == "edit":
            cmd.add_argument("text")
        elif name == "refine":
            cmd.add_argument("--prior", type=Path, required=True)
            cmd.add_argument("--extra", type=Path, help="registered extra observation directory")
        elif name != "rebuild":
            cmd.add_argument(
                "--sections",
                action="store_true",
                help="simulate extra measurements from a closed mesh",
            )
    args = parser.parse_args()
    os.umask(0o077)
    src, out = args.source, args.output
    if args.mode == "edit":
        print(edit(src, args.text, out))
    elif args.mode == "rebuild":
        cuts_module.rebuild(read(src), out)
    elif args.mode == "refine":
        extra = None
        if args.extra:
            with np.load(args.extra / "views.npz", allow_pickle=False) as z:
                extra = dict(
                    views=list(zip(z["depth"], z["mask"], strict=True)),
                    sections=read(args.extra / "sections.json"),
                )
        print(select(tube_generation_module.observations(src), args.prior, out, extra))
    else:
        check(not out.exists(), "choose fresh output")
        out.mkdir(parents=True)
        if args.sections:
            check(
                src.suffix.lower() in (".obj", ".stl") and src.stat().st_size <= 32 * 1024**2,
                "expected bounded mesh",
            )
            tri = read_mesh(src.read_bytes(), src.suffix.lower())
            arrays = targets(tri)[1]
        else:
            arrays = tube_generation_module.observations(src)
        hull_generation_module.generate(
            arrays,
            out / "baseline",
            upstream=hull_generation_module.upstream(args) if args.mode == "generate" else None,
        )
        result = select(arrays, out / "baseline", out / "original")
        if args.sections:
            extra = observe(tri, arrays)
            np.savez(out / "input.npz", **arrays)
            np.savez(
                out / "views.npz",
                depth=[v[0] for v in extra["views"]],
                mask=[v[1] for v in extra["views"]],
            )
            if "sections" in extra:
                sources_module.write(out / "sections.json", extra["sections"])
            result = select(arrays, out / "original", out / "extended", extra)
        print(result)


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "cut33": "cuts_module",
        "edit31": "profile_edits_module",
        "generate30": "tube_generation_module",
        "generate32": "hull_generation_module",
        "loft19_eval": "loft_scores_module",
        "observations23": "observations_module",
        "o": "sources_module",
        "repair29": "channel_repair_module",
        "section33": "cut_sections_module",
        "sections23": "sections_module",
    },
)
