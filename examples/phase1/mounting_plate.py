"""Four through-holes maintain the same edge margin as the plate grows."""

import cadquery as cq

w = 60
d = 40
t = 5
margin = 5
diameter = 4

result = (
    cq.Workplane("XY")
    .box(w, d, t)
    .faces(">Z")
    .workplane()
    .rarray(w - 2 * margin, d - 2 * margin, 2, 2)
    .hole(diameter)
)
