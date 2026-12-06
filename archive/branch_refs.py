"""Independent workplane reference for the default one-by-one thin configuration."""


def reference(p):
    import cadquery as cq

    size = p.get("pitch", 8) - 2 * p.get("clearance", 0.1)
    diameter = p.get("bumpDiam", 4.8)
    wall = (size - diameter) / 2
    return (
        cq.Workplane("XY")
        .box(size, size, p.get("height", 3.2))
        .faces("<Z")
        .shell(-wall)
        .faces(">Z")
        .workplane()
        .circle(diameter / 2)
        .extrude(p.get("bumpHeight", 1.8))
        .val()
    )


def cases(examples, root):
    src = examples / "Ex100_Lego_Brick.py"

    def save(p, i):
        path = root / f"branch-{i}.brep"
        reference(p).exportBrep(str(path))
        return str(path.resolve())

    return [
        dict(
            source=str(src.resolve()),
            reference=save({}, 0),
            edits=[
                dict(set=p, reference=save(p, i))
                for i, p in enumerate([{"pitch": 8.4}, {"bumpDiam": 5.1}, {"bumpHeight": 2}], 1)
            ],
        )
    ]
