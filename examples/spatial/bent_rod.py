import cadquery as cq

height = 12
bend = 1.0
radius = 1.0
rail = cq.Workplane("XZ").spline([(0, 0), (bend / 5, height / 2), (bend, height)])
part = cq.Workplane("XY").circle(radius).sweep(rail)
show_object(part)
