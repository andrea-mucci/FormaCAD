"""Spline loft construction, ray measurements and STEP exchange for open vessels."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ._common import need


def skin(u, t, xyz):
    """Sew the periodic seam using the common end tangent."""
    import cadquery as cq
    import numpy as np
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_BSplineSurface
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    from scipy.interpolate import make_interp_spline

    xyz[-1] = xyz[0]
    slope = np.stack((-xyz[0, :, 1], xyz[0, :, 0], t * 0), axis=1)
    su = make_interp_spline(u[:, 0], xyz, bc_type=([(1, slope)], [(1, slope)]))
    sv = make_interp_spline(t, su.c.transpose(1, 0, 2))
    ctrl = sv.c.transpose(1, 0, 2)
    grid = TColgp_Array2OfPnt(1, ctrl.shape[0], 1, ctrl.shape[1])
    for i, row in enumerate(ctrl.tolist(), 1):
        for j, pt in enumerate(row, 1):
            grid.SetValue(i, j, gp_Pnt(*pt))

    def knots(axis):
        ts, ns = np.unique(axis.t, return_counts=True)
        a, b = TColStd_Array1OfReal(1, len(ts)), TColStd_Array1OfInteger(1, len(ts))
        for i, (k, n) in enumerate(zip(ts.tolist(), ns.tolist()), 1):
            a.SetValue(i, k)
            b.SetValue(i, n)
        return a, b

    uk, um = knots(su)
    vk, vm = knots(sv)
    skin = Geom_BSplineSurface(grid, uk, vk, um, vm, su.k, sv.k)
    face = cq.Face(BRepBuilderAPI_MakeFace(skin, 1e-7).Face())

    def boundary(h):
        edge = cq.Edge(BRepBuilderAPI_MakeEdge(skin.VIso(h)).Edge())
        return cq.Wire.assembleEdges([edge])

    return face, boundary(t[0]), boundary(t[-1])


def build(p, surface):
    import cadquery as cq

    outer, foot, mouth = surface(p, False)
    inner, floor, lip = surface(p, True)
    faces = [
        outer,
        inner,
        cq.Face.makeFromWires(mouth, [lip]),
        cq.Face.makeFromWires(foot),
        cq.Face.makeFromWires(floor),
    ]
    shell = cq.Shell.makeShell(faces)
    need(shell.Closed(), "open loft")
    body = cq.Solid.makeSolid(shell)
    need(body.isValid() and len(body.Solids()) == 1, "solid integrity")
    return body


class Probe:
    """World-space rays. Normals come from the hit face of the solid under test."""

    def __init__(self, body):
        from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector

        self.tool = IntCurvesFace_ShapeIntersector()
        self.tool.Load(body.wrapped, 1.0e-7)

    def shoot(self, origin, direction):
        from OCP.gp import gp_Dir, gp_Lin, gp_Pnt

        s = self.tool
        s.Perform(gp_Lin(gp_Pnt(*origin), gp_Dir(*direction)), 0.00001, 500.0)
        need(s.IsDone(), "ray failed")
        self.indices = sorted(range(1, s.NbPnt() + 1), key=s.WParameter)
        return [s.WParameter(i) for i in self.indices]

    def wall(self, dx, dy):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.gp import gp_Pnt, gp_Vec

        s = self.tool
        i = self.indices[0]
        point, u, v = gp_Pnt(), gp_Vec(), gp_Vec()
        face = BRepAdaptor_Surface(s.Face(i))
        face.D1(s.UParameter(i), s.VParameter(i), point, u, v)
        n = u.Crossed(v)
        if dx * n.X() + dy * n.Y() < 0:
            n.Reverse()
        hits = self.shoot(point.Coord(), n.Coord())
        need(hits, "no normal exit")
        return hits[0]


def compare(parameters, surface, inspect, *, digest=False):
    """Recheck the exchanged solid against the same analytic dimensions."""
    import cadquery as cq

    body = build(parameters, surface)
    direct = inspect(body, parameters)
    with TemporaryDirectory() as work:
        path = Path(work) / "preview.step"
        body.exportStep(str(path))
        reread = cq.importers.importStep(str(path)).vals()
        need(len(reread) == 1, "STEP products")
        step = inspect(reread[0], parameters)
        delta = (
            abs(step["measured_mm3"] / direct["measured_mm3"] - 1)
            if "measured_mm3" in direct and "measured_mm3" in step
            else None
        )
        passed = direct["passed"] and step["passed"] and delta is not None and delta < 1e-5
        result = dict(passed=passed, direct=direct, step=step, volume_exchange_change=delta)
        if digest:
            result["step_sha256"] = sha256(path.read_bytes()).hexdigest()
        return result
