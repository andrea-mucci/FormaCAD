"""Disposable Linux OCCT worker for a single local STEP solid."""

from pathlib import Path
import resource


def main():
    for kind, n in [
        (resource.RLIMIT_AS, 3 * 1024**3),
        (resource.RLIMIT_CPU, 45),
        (resource.RLIMIT_FSIZE, 32 * 1024**2),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NOFILE, 96),
    ]:
        resource.setrlimit(kind, (n, n))

    import cadquery as cq

    shapes = cq.importers.importStep("source.step").vals()
    if len(shapes) != 1:
        raise ValueError("one root required")
    shape = shapes[0]
    while shape.ShapeType() == "Compound":
        children = list(shape)
        if len(children) != 1:
            raise ValueError("assembly")
        shape = children[0]
    if shape.ShapeType() != "Solid" or not shape.isValid() or not shape.Volume() > 0:
        raise ValueError("invalid or unsupported shape")
    vertices, faces = shape.tessellate(0.05, 0.2)
    if not (4 <= len(faces) <= 150000 and 4 <= len(vertices) <= 450000):
        raise ValueError("mesh limit")
    with Path("mesh.obj").open("x", encoding="ascii") as out:
        for v in vertices:
            out.write("v %.17g %.17g %.17g\n" % v.toTuple())
        for f in faces:
            out.write("f %d %d %d\n" % tuple(i + 1 for i in f))


if __name__ == "__main__":
    main()
