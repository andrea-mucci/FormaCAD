CAD_GRAPH = {'nodes': [{'id': 'plate',
            'op': 'box',
            'x': '-width/2',
            'y': '-depth/2',
            'z': 0,
            'w': 'width',
            'd': 'depth',
            'h': 'thickness'},
           {'id': 'profile0',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['h1_diameter/2', -1],
                       ['h1_diameter/2', 'thickness-h1_recess'],
                       ['h1_mouth/2', 'thickness-h1_recess'],
                       ['h1_mouth/2', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': 'h1_x',
            'y': 'h1_y',
            'z': 0},
           {'id': 'cut0', 'op': 'cut', 'a': 'plate', 'b': 'profile0'},
           {'id': 'profile1',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['h1_diameter/2', -1],
                       ['h1_diameter/2', 'thickness-(h1_mouth/2-h1_diameter/2)'],
                       ['h1_mouth/2+(h1_mouth/2-h1_diameter/2)/(h1_mouth/2-h1_diameter/2)',
                        'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': 'h2_x',
            'y': 'h2_y',
            'z': 0},
           {'id': 'cut1', 'op': 'cut', 'a': 'cut0', 'b': 'profile1'}],
 'final': 'cut1'}

def profile_solid(op, loops, plane, amount, offset):
    import cadquery as cq

    def vector(point):
        x, y = point
        return (x, 0, y) if plane == "XZ" else (x, y, 0)

    wires = []
    for loop in loops:
        prev = vector(loop[0])
        edges = []
        for item in loop[1:]:
            end = vector(item[-2:])
            if len(item) == 4:
                edge = cq.Edge.makeThreePointArc(prev, vector(item[:2]), end)
            else:
                edge = cq.Edge.makeLine(prev, end)
            edges.append(edge)
            prev = end
        wire = cq.Wire.assembleEdges(edges)
        if not wire.IsClosed() or not wire.isValid() or len(wire.Edges()) != len(edges):
            raise ValueError("invalid or disconnected profile")
        wires.append(wire)
    face = cq.Face.makeFromWires(wires[0], wires[1:])
    if not face.isValid() or face.Area() <= 1e-10 or len(face.Wires()) != len(wires):
        raise ValueError("invalid planar face or inner loop")
    if op == "revolve":
        bounds = face.BoundingBox()
        if bounds.xmin < -1e-6 and bounds.xmax > 1e-6:
            raise ValueError("profile crosses the rotation axis")
        if not 0 < amount <= 360:
            raise ValueError("sweep must be in (0,360] degrees")
        shape = cq.Solid.revolve(wires[0], wires[1:], amount, (0, 0, 0), vector((0, 1)))
    else:
        if amount <= 0:
            raise ValueError("positive extrusion required")
        shape = cq.Solid.extrudeLinear(wires[0], wires[1:], (0, 0, amount))
    if not shape.isValid() or len(shape.Solids()) != 1 or shape.Volume() <= 0:
        raise ValueError("profile did not produce a single valid solid")
    return shape.translate(offset)

import cadquery as cq

# Edit p and rerun. Lengths use mm and sweep angles use degrees.
p = {'width': 120.0, 'depth': 80.0, 'thickness': 14.0, 'h1_x': -28.0, 'h1_y': 12.0, 'h1_diameter': 6.0, 'h1_mouth': 13.0, 'h1_recess': 4.0, 'h2_x': 25.0, 'h2_y': -10.0}

s0 = cq.Solid.makeBox(p['width'], p['depth'], p['thickness'], (((-p['width']) / 2.0), ((-p['depth']) / 2.0), 0.0))
s1 = profile_solid('revolve', [[[0.0, -1.0], [(p['h1_diameter'] / 2.0), -1.0], [(p['h1_diameter'] / 2.0), (p['thickness'] - p['h1_recess'])], [(p['h1_mouth'] / 2.0), (p['thickness'] - p['h1_recess'])], [(p['h1_mouth'] / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, (p['h1_x'], p['h1_y'], 0.0))
s2 = s0.cut(s1)
s3 = profile_solid('revolve', [[[0.0, -1.0], [(p['h1_diameter'] / 2.0), -1.0], [(p['h1_diameter'] / 2.0), (p['thickness'] - ((p['h1_mouth'] / 2.0) - (p['h1_diameter'] / 2.0)))], [((p['h1_mouth'] / 2.0) + (((p['h1_mouth'] / 2.0) - (p['h1_diameter'] / 2.0)) / ((p['h1_mouth'] / 2.0) - (p['h1_diameter'] / 2.0)))), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, (p['h2_x'], p['h2_y'], 0.0))
s4 = s2.cut(s3)

result = cq.Workplane('XY').newObject([s4])
if 'show_object' in globals():
    show_object(result)
