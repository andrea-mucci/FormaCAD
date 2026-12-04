import cadquery as cq
base = 42.0
waist = 32.0
top = 18.0
lower = 14.0
upper = 9.0
part = (cq.Workplane("XY").circle(base / 2)
    .workplane(offset=lower).circle(waist / 2)
    .workplane(offset=upper).circle(top / 2).loft(ruled=True))
show_object(part)
