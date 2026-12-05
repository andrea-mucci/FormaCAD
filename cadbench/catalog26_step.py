"""Bounded STEP tessellation worker for a reviewed private download."""

from pathlib import Path
import resource


def main():
    for kind, n in [
        (resource.RLIMIT_AS, 4 * 1024**3),
        (resource.RLIMIT_CPU, 90),
        (resource.RLIMIT_FSIZE, 32 * 1024**2),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NOFILE, 96),
    ]:
        resource.setrlimit(kind, (n, n))
    import cadquery as cq

    roots = cq.importers.importStep("source.step").vals()

    def leaves(shape):
        if shape.ShapeType() in ("Compound", "CompSolid"):
            for child in shape:
                yield from leaves(child)
        elif shape.ShapeType() == "Solid" and shape.isValid() and shape.Volume() > 0:
            yield shape
        else:
            raise ValueError("expected only valid solids")

    solids = [s for root in roots for s in leaves(root)]
    if not 1 <= len(solids) <= 24:
        raise ValueError("solid count")
    body = solids[0].fuse(*solids[1:]).clean() if len(solids) > 1 else solids[0]
    if not body.isValid() or len(body.Solids()) != 1 or len(body.Shells()) != 1:
        raise ValueError("expected a single closed exterior")
    vertices, faces = body.tessellate(0.05, 0.2)
    if not 4 <= len(faces) <= 150000:
        raise ValueError("mesh limit")
    with Path("mesh.obj").open("x", encoding="ascii") as out:
        for v in vertices:
            out.write("v %.17g %.17g %.17g\n" % v.toTuple())
        for f in faces:
            out.write("f %d %d %d\n" % tuple(i + 1 for i in f))
    Path("volume").write_text(str(body.Volume()))


if __name__ == "__main__":
    main()
