"""Interpolate a tube as a smooth editable B-spline and check STEP round trips."""

import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.Geom import Geom_BSplineSurface
from OCP.gp import gp_Pnt
from OCP.TColgp import TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfInteger as Ints, TColStd_Array1OfReal as Reals
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

import formacad.kernel.section_loft as section_loft_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.sections as sections_module
import formacad.data.sweep_examples as sweep_examples_module
import formacad.kernel.tube as tube_module
from formacad.data.mesh_io import check


def rings(r):
    check(r["schema"] == tube_module.SCHEMA, "unknown recipe")
    sweep_examples_module.mesh(dict(r, schema="formacad.sweep29.v1"))  # shared dimension bounds
    center = np.asarray(r["center_mm"], float)
    check(center.shape == (3,) and np.isfinite(center).all(), "invalid center")
    a = np.linspace(0, np.deg2rad(r["angle_deg"]), 49)[:, None]
    b = np.arange(16)[None, :] * np.pi / 8
    wave = r["waves"] * a + r["phase"]
    width = r["thickness_ratio"] * (1 + r["taper"] * np.sin(wave))
    rho = 1 + 0.4 * r["bend"] * np.sin(wave) + width * np.cos(b)
    z = r["bend"] * np.cos(wave) + r["aspect"] * width * np.sin(b)
    xyz = r["radius_mm"] * np.stack([rho * np.cos(a), rho * np.sin(a), z], axis=-1)
    return center + xyz @ Rotation.from_rotvec(r["rotation"]).as_matrix().T


def build(r):
    loop = r["angle_deg"] == 360
    xyz = rings(r)
    n = xyz.shape[1]
    eye = np.eye(n)
    weights = (4 * eye + np.roll(eye, 1, 0) + np.roll(eye, -1, 0)) / 6
    xyz = np.linalg.solve(weights, xyz)
    if loop:
        xyz[-1] = xyz[0]
    t = np.arange(len(xyz), dtype=float)
    slope = CubicSpline(t, xyz, bc_type="periodic" if loop else "not-a-knot")(t, 1)
    poles = [xyz[0]]
    for i in range(len(t) - 1):
        poles.extend([xyz[i] + slope[i] / 3, xyz[i + 1] - slope[i + 1] / 3, xyz[i + 1]])
    grid = TColgp_Array2OfPnt(1, n, 1, len(poles))
    for j, layer in enumerate(poles, 1):
        for i, point in enumerate(layer, 1):
            grid.SetValue(i, j, gp_Pnt(*point))
    surface = Geom_BSplineSurface(
        grid,
        section_loft_module.array(Reals, list(range(n + 1))),
        section_loft_module.array(Reals, t.tolist()),
        section_loft_module.array(Ints, [1] * (n + 1)),
        section_loft_module.array(Ints, [4] + [3] * (len(t) - 2) + [4]),
        3,
        3,
        True,
        False,
    )
    face = cq.Face(BRepBuilderAPI_MakeFace(surface, 1e-7).Face())
    faces = [face]
    if not loop:
        caps = [e for e in face.Edges() if e.IsClosed()]
        check(len(caps) == 2, "missing cap")
        faces.extend(cq.Face.makeFromWires(cq.Wire.assembleEdges([e])) for e in caps)
    if loop:
        from OCP.BRep import BRep_Builder
        from OCP.TopoDS import TopoDS_Shell

        builder = BRep_Builder()
        shell = TopoDS_Shell()
        builder.MakeShell(shell)
        builder.Add(shell, face.wrapped)
        solid = cq.Solid.makeSolid(cq.Shell(shell))
    else:
        solid = cq.Solid.makeSolid(cq.Shell.makeShell(faces))
    check(
        solid.isValid() and solid.Volume() > 0 and sections_module.genus(solid) == int(loop),
        "invalid tube",
    )
    return solid


def export(r, path):
    solid = build(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "part.step"
        solid.exportStep(str(stage))
        reopened = channel_repair_module.reopen(stage)
        check(
            sections_module.genus(reopened) == int(r["angle_deg"] == 360)
            and np.isclose(solid.Volume(), reopened.Volume(), rtol=1e-4),
            "changed STEP",
        )
        os.link(stage, path)
    return reopened


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "loft26": "section_loft_module",
        "repair29": "channel_repair_module",
        "sections23": "sections_module",
        "sweeps29": "sweep_examples_module",
        "tube30": "tube_module",
    },
)
