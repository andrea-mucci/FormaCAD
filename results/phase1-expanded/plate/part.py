import cadquery as cq

# Edit these dimensions (mm) and rerun.
p = {'width': 72.0, 'depth': 44.0, 'thickness': 8.0, 'margin': 11.0, 'bore': 4.5, 'seat': 8.0, 'recess': 3.0, 'corner': 4.0}

s0 = cq.Solid.makeCylinder((p['bore'] / 2.0), ((p['thickness'] + 1.0) + 1.0), ((0.0 + ((p['width'] - (2.0 * p['margin'])) * (-0.5))), (0.0 + ((p['depth'] - (2.0 * p['margin'])) * (-0.5))), ((0.0 - (p['thickness'] / 2.0)) - 1.0)))
s1 = cq.Solid.makeCylinder((p['seat'] / 2.0), (p['recess'] + 1.0), ((0.0 + ((p['width'] - (2.0 * p['margin'])) * (-0.5))), (0.0 + ((p['depth'] - (2.0 * p['margin'])) * (-0.5))), (((0.0 - (p['thickness'] / 2.0)) + p['thickness']) - p['recess'])))
s2 = cq.Solid.makeCylinder((p['bore'] / 2.0), ((p['thickness'] + 1.0) + 1.0), ((0.0 + ((p['width'] - (2.0 * p['margin'])) * (-0.5))), (0.0 + ((p['depth'] - (2.0 * p['margin'])) * 0.5)), ((0.0 - (p['thickness'] / 2.0)) - 1.0)))
s3 = cq.Solid.makeCylinder((p['seat'] / 2.0), (p['recess'] + 1.0), ((0.0 + ((p['width'] - (2.0 * p['margin'])) * (-0.5))), (0.0 + ((p['depth'] - (2.0 * p['margin'])) * 0.5)), (((0.0 - (p['thickness'] / 2.0)) + p['thickness']) - p['recess'])))
s4 = cq.Solid.makeCylinder((p['bore'] / 2.0), ((p['thickness'] + 1.0) + 1.0), ((0.0 + ((p['width'] - (2.0 * p['margin'])) * 0.5)), (0.0 + ((p['depth'] - (2.0 * p['margin'])) * (-0.5))), ((0.0 - (p['thickness'] / 2.0)) - 1.0)))
s5 = cq.Solid.makeCylinder((p['seat'] / 2.0), (p['recess'] + 1.0), ((0.0 + ((p['width'] - (2.0 * p['margin'])) * 0.5)), (0.0 + ((p['depth'] - (2.0 * p['margin'])) * (-0.5))), (((0.0 - (p['thickness'] / 2.0)) + p['thickness']) - p['recess'])))
s6 = cq.Solid.makeCylinder((p['bore'] / 2.0), ((p['thickness'] + 1.0) + 1.0), ((0.0 + ((p['width'] - (2.0 * p['margin'])) * 0.5)), (0.0 + ((p['depth'] - (2.0 * p['margin'])) * 0.5)), ((0.0 - (p['thickness'] / 2.0)) - 1.0)))
s7 = cq.Solid.makeCylinder((p['seat'] / 2.0), (p['recess'] + 1.0), ((0.0 + ((p['width'] - (2.0 * p['margin'])) * 0.5)), (0.0 + ((p['depth'] - (2.0 * p['margin'])) * 0.5)), (((0.0 - (p['thickness'] / 2.0)) + p['thickness']) - p['recess'])))
s8 = cq.Solid.makeBox((((p['width'] / 2.0) - p['corner']) + ((p['width'] / 2.0) - p['corner'])), p['depth'], p['thickness'], (((0.0 - (p['width'] / 2.0)) + p['corner']), (0.0 - (p['depth'] / 2.0)), (0.0 - (p['thickness'] / 2.0))))
s9 = cq.Solid.makeBox(p['width'], (((p['depth'] / 2.0) - p['corner']) + ((p['depth'] / 2.0) - p['corner'])), p['thickness'], ((0.0 - (p['width'] / 2.0)), ((0.0 - (p['depth'] / 2.0)) + p['corner']), (0.0 - (p['thickness'] / 2.0))))
s10 = s8.fuse(s9)
s11 = cq.Solid.makeCylinder(p['corner'], p['thickness'], (((0.0 - (p['width'] / 2.0)) + p['corner']), ((0.0 - (p['depth'] / 2.0)) + p['corner']), (0.0 - (p['thickness'] / 2.0))))
s12 = s10.fuse(s11)
s13 = cq.Solid.makeCylinder(p['corner'], p['thickness'], (((0.0 - (p['width'] / 2.0)) + p['corner']), (((0.0 - (p['depth'] / 2.0)) + p['depth']) - p['corner']), (0.0 - (p['thickness'] / 2.0))))
s14 = s12.fuse(s13)
s15 = cq.Solid.makeCylinder(p['corner'], p['thickness'], ((((0.0 - (p['width'] / 2.0)) + p['width']) - p['corner']), ((0.0 - (p['depth'] / 2.0)) + p['corner']), (0.0 - (p['thickness'] / 2.0))))
s16 = s14.fuse(s15)
s17 = cq.Solid.makeCylinder(p['corner'], p['thickness'], ((((0.0 - (p['width'] / 2.0)) + p['width']) - p['corner']), (((0.0 - (p['depth'] / 2.0)) + p['depth']) - p['corner']), (0.0 - (p['thickness'] / 2.0))))
s18 = s16.fuse(s17)
s19 = s18.cut(s0)
s20 = s19.cut(s1)
s21 = s20.cut(s2)
s22 = s21.cut(s3)
s23 = s22.cut(s4)
s24 = s23.cut(s5)
s25 = s24.cut(s6)
s26 = s25.cut(s7)

result = cq.Workplane('XY').newObject([s26])
if 'show_object' in globals():
    show_object(result)
