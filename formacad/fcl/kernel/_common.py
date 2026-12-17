"""Serial Boolean operations and temporary STEP exchange for assemblies."""

from pathlib import Path
from tempfile import TemporaryDirectory


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def boolean(left, right, operation):
    import cadquery as cq
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.TopTools import TopTools_ListOfShape

    op = dict(cut=BRepAlgoAPI_Cut, fuse=BRepAlgoAPI_Fuse, common=BRepAlgoAPI_Common)[operation]()
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(left.wrapped)
    tools.Append(right.wrapped)
    op.SetArguments(args)
    op.SetTools(tools)
    op.SetRunParallel(False)
    op.SetNonDestructive(True)
    op.Build()
    need(op.IsDone(), "incomplete boolean")
    return cq.Shape.cast(op.Shape())


def assembly(dimensions, solids, inspect):
    """Measure direct and reimported solids independently of STEP ordering."""
    import cadquery as cq

    direct = inspect(dimensions, solids)
    with TemporaryDirectory() as work:
        path = Path(work) / "assembly.step"
        cq.Compound.makeCompound(solids).exportStep(str(path))
        reread = cq.importers.importStep(str(path)).solids().vals()
        return direct, inspect(dimensions, reread)
