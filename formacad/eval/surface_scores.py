"""Compare two observation models on fresh independently tessellated smooth solids."""

import formacad.kernel.channel_step as channel_step_module
import formacad.inspect.connections as connections_module
import formacad.models.feedback_encoder as feedback_encoder_module
import formacad.data.feedback_examples as feedback_examples_module
import formacad.solvers.fluted_fit as fluted_fit_module
import formacad.data.fluted as fluted_module
import formacad.solvers.metric_fit as metric_fit_module
import formacad.solvers.reconstruction as reconstruction_module
import formacad.data.sources as sources_module
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import formacad.eval.fit_scores as fit_scores_module
import formacad.kernel.surfaces as surfaces_module
import formacad.eval.reconstruction_scores as reconstruction_scores_module

START = 12700000


def case(job):
    folder, index, editor = job
    folder.mkdir()
    source = folder / "nominal.step"
    shape = channel_step_module.build(fluted_module.design(index))
    shape.exportStep(str(source))
    obs = fit_scores_module.remesh(source, index, noise=0.1)
    f = feedback_examples_module
    draft = f.predict(f.model(editor), obs)
    nominal = metric_fit_module.measure(shape)
    links = connections_module.links(shape, nominal)
    rows = {}
    for name, solver in (("faceted", fluted_fit_module), ("smooth", surfaces_module)):
        try:
            recipe, fit = solver.refine(obs, draft)
            geometry = reconstruction_module.export(recipe, folder / (name + ".step"))
            rows[name] = dict(
                recipe=recipe,
                fit=fit,
                **reconstruction_scores_module.score(geometry, nominal, links, fit["questions"]),
            )
        except (ValueError, RuntimeError) as exc:
            rows[name] = dict(error=str(exc))
    sources_module.write(folder / "score.json", rows)
    print(index, flush=True)
    return rows


def run(editor, output, count, workers):
    reconstruction_scores_module.check(
        1 <= count <= 256 and 1 <= workers <= 8, "invalid study size"
    )
    before = connections_module.digest(editor)
    output.mkdir(parents=True, mode=0o700)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(
            pool.map(case, ((output / str(i), i, editor) for i in range(START, START + count)))
        )
    reconstruction_scores_module.check(
        before == connections_module.digest(editor), "changed editor"
    )
    summary = {
        k: reconstruction_scores_module.aggregate([r[k] for r in rows])
        for k in ("faceted", "smooth")
    }
    sources_module.write(
        output / "summary.json",
        dict(
            **feedback_encoder_module.PRIVATE,
            editor=before,
            start=START,
            count=count,
            summary=summary,
        ),
    )
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("editor", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--count", type=int, default=18)
    p.add_argument("--workers", type=int, default=2)
    print(run(**vars(p.parse_args())))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "precision42_eval": "fit_scores_module",
        "surface42": "surfaces_module",
        "e": "reconstruction_scores_module",
        "c": "connections_module",
    },
)
