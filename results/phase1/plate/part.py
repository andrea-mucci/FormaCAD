import cadquery as cq

# Edit these dimensions (mm) and rerun.
p = {'w': 60.0, 'd': 40.0, 't': 5.0, 'margin': 5.0, 'diameter': 4.0}

s0 = cq.Solid.makeBox(p['w'], p['d'], p['t'], ((0.0 - (p['w'] / 2.0)), (0.0 - (p['d'] / 2.0)), (0.0 - (p['t'] / 2.0))))
s1 = cq.Solid.makeCylinder((p['diameter'] / 2.0), ((p['t'] + 1.0) + 1.0), (((p['w'] - (2.0 * p['margin'])) * (-0.5)), ((p['d'] - (2.0 * p['margin'])) * (-0.5)), ((0.0 - (p['t'] / 2.0)) - 1.0)))
s2 = s0.cut(s1)
s3 = cq.Solid.makeCylinder((p['diameter'] / 2.0), ((p['t'] + 1.0) + 1.0), (((p['w'] - (2.0 * p['margin'])) * (-0.5)), ((p['d'] - (2.0 * p['margin'])) * 0.5), ((0.0 - (p['t'] / 2.0)) - 1.0)))
s4 = s2.cut(s3)
s5 = cq.Solid.makeCylinder((p['diameter'] / 2.0), ((p['t'] + 1.0) + 1.0), (((p['w'] - (2.0 * p['margin'])) * 0.5), ((p['d'] - (2.0 * p['margin'])) * (-0.5)), ((0.0 - (p['t'] / 2.0)) - 1.0)))
s6 = s4.cut(s5)
s7 = cq.Solid.makeCylinder((p['diameter'] / 2.0), ((p['t'] + 1.0) + 1.0), (((p['w'] - (2.0 * p['margin'])) * 0.5), ((p['d'] - (2.0 * p['margin'])) * 0.5), ((0.0 - (p['t'] / 2.0)) - 1.0)))
s8 = s6.cut(s7)

result = cq.Workplane('XY').newObject([s8])
if 'show_object' in globals():
    show_object(result)
