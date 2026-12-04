"""Complete and repair a nine-feature fixture plate, then verify its editable exports."""

import argparse
import json
from pathlib import Path
import tempfile

from . import affine, chat11, chat13, dialog11, draft13, import_fc, unified_geometry as geometry
from .design import build, compare_shapes
from .hybrid_native import require

PART = (
    "Plate 150 x 100 x 10 mm. Add a counterbore at (-50, -30) diameter 5 mouth 10 "
    "repeat 3 along X pitch ? repeat 2 along Y pitch 60. "
    "Bored boss at (-40, 0) diameter 24 height 6 bore 8. "
    "Horizontal slot at (0, 0) length 30 width 7. "
    "Recessed boss at (40, 0) height 6 bore 10 depth 4."
)
ANSWERS = ["3 mm", "5 cm", "same as feature 7"]
COMMANDS = [
    "set feature 1 depth to 12 mm",
    "/fit-pair thickness 0 3 0.5",
    "/apply 1",
    "/save",
    "/quit",
]
EDITS = [
    dict(f1_pitch_x=46, f1_pitch_y=63),
    dict(f7_diameter=26, f8_length=32),
    dict(f1_diameter=6, f1_recess=5),
]


def reimport(folder, q):
    with tempfile.TemporaryDirectory() as tmp:
        graph = import_fc.extract(folder / "part.FCStd", Path(tmp) / "ref.brep")
    mapping = json.loads((folder / "native.json").read_text())["parameters"]
    checks = []
    for e in [{}, *q["edits"]]:
        patch = e
        if graph["metadata"].get("history_scope") != "original_constraints" and not graph[
            "metadata"
        ].get("original_parameter_keys"):
            patch = {mapping[k].split(".")[-1]: v for k, v in e.items()}
        check = compare_shapes(geometry.oracle(q, e), build(graph, patch or None)[0])
        require(check["ok"], "FreeCAD reimport disagrees with reference")
        checks.append(dict(edit=e, relative_difference=check["relative_difference"]))
    chat11.write_json(folder / "reimport.json", checks)


def run(root, native=False):
    inputs = iter([*ANSWERS, "accept", *COMMANDS])

    def read(prompt):
        value = next(inputs)
        print(prompt + value)
        return value

    a = chat13.initial(PART, root / "draft", read)
    require(draft13.rebuild(**a["trace"])["request"] == a["request"], "Draft replay failed")
    state = chat13.approve(a, root / "initial", read)
    state = chat11.run(state, root / "chat", read, mode="gen13")
    require(dialog11.load(root / "chat/turn-002/session.json") == state, "Edit replay failed")
    q = dialog11.reviewed(state)
    values = affine.expand_parameters(q)
    require(
        values["thickness"] == 12.5 and values["f6_recess"] == 12 and values["f9_diameter"] == 24,
        "Check the chosen repair",
    )
    if native:
        q = q | dict(edits=EDITS)
        folder = root / "native"
        require(geometry.export(q, folder)["ok"], "Native export failed")
        reimport(folder, q)
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--native", action="store_true")
    a = p.parse_args()
    run(a.output, a.native)
