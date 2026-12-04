import cadquery as cq

# Edit p and rerun. Lengths use mm and sweep angles use degrees.
p = {'p0': 100.6, 'p1': 80.5, 'p2': 21.8, 'p3': 4.572, 'p4': 3.1, 'p5': 5.3}

s0 = cq.Solid.makeBox(p['p0'], p['p1'], p['p2'], (((-p['p0']) / 2.0), ((-p['p1']) / 2.0), 0.0))
s1 = cq.Solid.makeCylinder((p['p3'] / 2.0), p['p4'], (0.0, 0.0, p['p2']))
s2 = s0.fuse(s1)
s3 = cq.Solid.makeCylinder((p['p3'] / 2.0), p['p5'], (0.0, ((-p['p1']) / 4.0), p['p2']))
s4 = s2.fuse(s3)
s5 = cq.Solid.makeCylinder((p['p3'] / 2.0), p['p5'], (0.0, (p['p1'] / 4.0), p['p2']))
s6 = s4.fuse(s5)
s7 = cq.Solid.makeCylinder((p['p3'] / 2.0), (p['p2'] + 2.0), (((-p['p0']) / 4.0), ((-p['p1']) / 4.0), -1.0))
s8 = s6.cut(s7)
s9 = cq.Solid.makeCylinder((p['p3'] / 2.0), (p['p2'] + 2.0), (((-p['p0']) / 4.0), (p['p1'] / 4.0), -1.0))
s10 = s8.cut(s9)
s11 = cq.Solid.makeCylinder((p['p3'] / 2.0), (p['p2'] + 2.0), ((p['p0'] / 4.0), ((-p['p1']) / 4.0), -1.0))
s12 = s10.cut(s11)
s13 = cq.Solid.makeCylinder((p['p3'] / 2.0), (p['p2'] + 2.0), ((p['p0'] / 4.0), (p['p1'] / 4.0), -1.0))
s14 = s12.cut(s13)

result = cq.Workplane('XY').newObject([s14])
if 'show_object' in globals():
    show_object(result)
