"""Rounded annular profile. Lengths in mm and sweep in degrees."""
import cadquery as cq

inner = 14
outer = 22
height = 10
bulge = 2
sweep = 360

result = (
    cq.Workplane("XZ")
    .moveTo(inner, 0)
    .lineTo(outer, 0)
    .lineTo(outer, 2)
    .threePointArc((outer + bulge, height / 2), (outer, height - 2))
    .lineTo(outer, height)
    .lineTo(inner, height)
    .close()
    .revolve(sweep)
)
