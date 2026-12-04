"""A rounded mounting plate with four recessed fasteners. Dimensions in mm."""
import cadquery as cq

width = 72
depth = 44
thickness = 8
margin = 11
bore = 4.5
seat = 8
recess = 3
corner = 4

result = (
    cq.Workplane("XY")
    .box(width, depth, thickness)
    .faces(">Z")
    .workplane()
    .rarray(width - 2 * margin, depth - 2 * margin, 2, 2)
    .cboreHole(bore, seat, recess)
    .edges("|Z")
    .fillet(corner)
)
