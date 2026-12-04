import cadquery as cq

# Edit p and rerun. Lengths use mm and sweep angles use degrees.
p = {'p0': 110.7, 'p1': 84.3, 'p2': 22.6, 'p3': 5.1, 'p4': 2.7}

s0 = cq.Solid.makeBox(p['p1'], p['p0'], p['p2'], (((-p['p1']) / 2.0), ((-p['p0']) / 2.0), 0.0))
s1 = cq.Solid.makeCylinder((p['p3'] / 2.0), p['p4'], (0.0, 0.0, p['p2']))
s2 = s0.fuse(s1)
s3 = cq.Solid.makeCylinder((p['p3'] / 2.0), (p['p2'] + 2.0), (((-p['p1']) / 4.0), ((-p['p0']) / 4.0), -1.0))
s4 = s2.cut(s3)
s5 = cq.Solid.makeCylinder((p['p3'] / 2.0), (p['p2'] + 2.0), (((-p['p1']) / 4.0), (p['p0'] / 4.0), -1.0))
s6 = s4.cut(s5)
s7 = cq.Solid.makeCylinder((p['p3'] / 2.0), (p['p2'] + 2.0), ((p['p1'] / 4.0), ((-p['p0']) / 4.0), -1.0))
s8 = s6.cut(s7)
s9 = cq.Solid.makeCylinder((p['p3'] / 2.0), (p['p2'] + 2.0), ((p['p1'] / 4.0), (p['p0'] / 4.0), -1.0))
s10 = s8.cut(s9)

result = cq.Workplane('XY').newObject([s10])
if 'show_object' in globals():
    show_object(result)
