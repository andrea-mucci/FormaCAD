"""Reviewed CadQuery reference construction using the original workplane operations."""


def reference(p):
    import cadquery as cq

    return (
        cq.Workplane("front")
        .box(4, 4, p.get("thickness", 0.25))
        .faces(">Z")
        .workplane()
        .transformed(offset=(0, -1.5, 1), rotate=(p.get("tilt", 60), 0, 0))
        .rect(1.5, 1.5, forConstruction=True)
        .vertices()
        .hole(p.get("diameter", 0.25))
        .val()
    )


def cases(examples, root):
    source = examples / "Ex015_Rotated_Workplanes.py"

    def save(p, i):
        path = root / f"inclined-{i}.brep"
        reference(p).exportBrep(str(path))
        return str(path.resolve())

    return [
        dict(
            source=str(source.resolve()),
            reference=save({}, 0),
            edits=[
                dict(set=p, reference=save(p, i))
                for i, p in enumerate([{"tilt": 55}, {"diameter": 0.3}, {"thickness": 0.35}], 1)
            ],
        )
    ]
