"""Native worker for a single validated sketch recipe. No source document is opened."""

import json
from pathlib import Path
import sys


def main(request, result):
    import FreeCAD as App
    import rebuild_fc

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from cadbench.solver_writer import solved_loops

    job = json.loads(request.read_text())
    doc = App.newDocument("Solve")
    try:
        names = rebuild_fc.compile_doc(doc, job)
        rebuild_fc.checked_shape(doc, job, names, job["parameters"])
        result.write_text(json.dumps(solved_loops(doc), allow_nan=False))
    finally:
        App.closeDocument(doc.Name)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
