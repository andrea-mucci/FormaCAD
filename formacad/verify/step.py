"""Review artifacts. No machining or printing authorisation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from math import isclose

from formacad.fdl.schema import Failure
from .measure import measure, validate_shapes


def combined(shapes):
    import cadquery as cq

    return cq.Compound.makeCompound(list(shapes.values()))


def roundtrip(shapes, path):
    import cadquery as cq

    validate_shapes(shapes)
    combined(shapes).exportStep(str(path))
    reopened = {"step": cq.Compound.makeCompound(cq.importers.importStep(str(path)).vals())}
    validate_shapes(reopened)
    for metric in ("bodies", "volume", "xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
        before, after = (measure(data, {"metric": metric}) for data in (shapes, reopened))
        if not isclose(before, after, abs_tol=1e-5, rel_tol=1e-6):
            raise Failure("STEP", "roundtrip", before, after, "Inspect reopened " + metric + ".")
    return reopened


def preview(shapes, directory):
    import cadquery as cq

    folder = Path(directory)
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        roundtrip(shapes, stage / "design.step")
        scene = combined(shapes)
        scene.exportStl(
            str(stage / "design.stl"), tolerance=0.05, angularTolerance=0.1, parallel=False
        )
        image = cq.exporters.getSVG(scene, opts={"width": 960, "height": 720, "showHidden": False})
        (stage / "preview.svg").write_text(image)
        for file in stage.iterdir():
            if not file.stat().st_size:
                raise ValueError("empty preview")
            file.replace(folder / file.name)
