"""Six equally spaced mounting holes, with two different edge finishes."""
import cadquery as cq

width = 80
thickness = 8
pitch_radius = 26
diameter = 6
bevel = 0.8
rounding = 1.2

result = (
    cq.Workplane("XY")
    .box(width, width, thickness)
    .faces(">Z")
    .workplane()
    .polarArray(pitch_radius, 0, 360, 6)
    .hole(diameter)
    .edges(">Z")
    .chamfer(bevel)
    .edges("<Z")
    .fillet(rounding)
)
