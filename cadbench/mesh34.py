"""Trusted, editable plate templates for headless Blender and OpenSCAD."""

import math
from pathlib import Path
import shutil


_SCAD = """
// Dimensions in millimetres. Zero diameter disables the bore.
$fn = 128;
difference() {
    cube([width, length, thickness], center=true);
    if (diameter > 0)
        cylinder(h=2*thickness, d=diameter, center=true);
}
"""

_BLENDER = """
from pathlib import Path
import bpy

scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 0.001
scene.unit_settings.length_unit = "MILLIMETERS"
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.mesh.primitive_cube_add(size=1)
plate = bpy.context.object
plate.name = "Plate"
plate.scale = (width, length, thickness)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
if diameter:
    bpy.ops.mesh.primitive_cylinder_add(vertices=128, radius=diameter/2, depth=2*thickness)
    cutter = bpy.context.object
    cutter.name = "Through bore"
    cutter.display_type = "WIRE"
    cutter.hide_render = True
    mod = plate.modifiers.new(name="Through bore", type="BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter
    cutter.select_set(False)
    cutter.hide_set(True)

# Retain the live modifier and its cutter. Export only the evaluated plate.
plate.select_set(True)
bpy.context.view_layer.objects.active = plate
bpy.ops.wm.save_as_mainfile(filepath=str(Path("part.blend").resolve()))
bpy.ops.wm.stl_export(filepath=str(Path("part.stl").resolve()),
                      export_selected_objects=True, apply_modifiers=True,
                      use_scene_unit=False, ascii_format=False)
"""


def blender_binary() -> str:
    # Classic Snap also ships a standalone executable usable in a restricted worker.
    found = shutil.which("blender")
    bundled = Path("/snap/blender/current/blender")
    if found in (None, "/snap/bin/blender") and bundled.is_file():
        return str(bundled)
    return found or "blender"


def command(tool: str, spec: dict, work: Path) -> list[str]:
    """Write only numeric parameters into fixed templates. Run the argv in work."""
    names = ("width", "length", "thickness", "diameter")
    if tool not in ("blender", "openscad"):
        raise ValueError("unsupported mesh tool")
    if not work.is_absolute() or set(spec) != set(names):
        raise ValueError("expected absolute work path and plate fields")
    if any(type(spec[k]) not in (int, float) for k in names):
        raise ValueError("expected numeric dimensions")
    width, length, thickness, diameter = dims = tuple(float(spec[k]) for k in names)
    if (
        not all(map(math.isfinite, dims))
        or min(width, length, thickness) <= 0
        or not 0 <= diameter < min(width, length)
    ):
        raise ValueError("invalid plate dimensions")
    scad = tool == "openscad"
    script = "part.scad" if scad else "part.py"
    end = ";\n" if scad else "\n"
    params = "".join(f"{key} = {value!r}{end}" for key, value in zip(names, dims))
    with (work / script).open("x", encoding="utf-8") as stream:
        stream.write(params + (_SCAD if scad else _BLENDER))
    if scad:
        return ["openscad", "--export-format", "binstl", "-o", "part.stl", script]
    return [
        blender_binary(),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--threads",
        "1",
        "--python-exit-code",
        "1",
        "--python",
        script,
    ]
