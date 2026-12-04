import cadquery as cq
diameter = 4.0
height = 30.0
bend = 5.0
rail = cq.Workplane("XZ").spline([(0, 0), (bend / 5, height / 2), (bend, height)])
part = cq.Workplane("XY").circle(diameter / 2).sweep(rail)
show_object(part)
