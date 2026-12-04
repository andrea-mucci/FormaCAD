import cadquery as cq

# Edit p and rerun. Lengths use mm and sweep angles use degrees.
p = {'p0': 100.0, 'p1': 72.8, 'p2': 12.0, 'p3': 6.5, 'p4': 3.6}

s0 = cq.Solid.makeBox(p['p1'], p['p0'], p['p2'], (((-p['p1']) / 2.0), ((-p['p0']) / 2.0), 0.0))
s1 = cq.Solid.makeCylinder((p['p3'] / 2.0), (p['p2'] + 2.0), (0.0, 0.0, -1.0))
s2 = s0.cut(s1)
s3 = cq.Solid.makeCylinder((p['p3'] / 2.0), p['p4'], (0.0, ((-p['p0']) / 4.0), p['p2']))
s4 = s2.fuse(s3)
s5 = cq.Solid.makeCylinder((p['p3'] / 2.0), p['p4'], (0.0, (p['p0'] / 4.0), p['p2']))
s6 = s4.fuse(s5)

result = cq.Workplane('XY').newObject([s6])
if 'show_object' in globals():
    show_object(result)
