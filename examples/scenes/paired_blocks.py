import cadquery as cq

width = 12
block = cq.Workplane("XY").box(width, 4, 3)
spacer = cq.Workplane("XY").box(3, 3, width / 2)
show_object(block)
show_object(block.rotate((1, 0, 0), (1, 0, 1), 90).translate((20, 0, 2)))
show_object(spacer.translate((0, 10, 0)))
