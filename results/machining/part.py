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
                       ['bore/2', -1],
                       ['bore/2', 'thickness-seat_depth'],
                       ['head/2', 'thickness-seat_depth'],
                       ['head/2', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': '-spacing',
            'y': 'row_y',
            'z': 0},
           {'id': 'cut0', 'op': 'cut', 'a': 'plate', 'b': 'profile0'},
           {'id': 'profile1',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['bore/2', -1],
                       ['bore/2', 'thickness-seat_depth'],
                       ['head/2', 'thickness-seat_depth'],
                       ['head/2', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': 'spacing',
            'y': 'row_y',
            'z': 0},
           {'id': 'cut1', 'op': 'cut', 'a': 'cut0', 'b': 'profile1'},
           {'id': 'profile2',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['bore/2', -1],
                       ['bore/2', 'thickness-(head/2-bore/2)'],
                       ['head/2+(head/2-bore/2)/(head/2-bore/2)', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': '-spacing',
            'y': '-row_y',
            'z': 0},
           {'id': 'cut2', 'op': 'cut', 'a': 'cut1', 'b': 'profile2'},
           {'id': 'profile3',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['bore/2', -1],
                       ['bore/2', 'thickness-(head/2-bore/2)'],
                       ['head/2+(head/2-bore/2)/(head/2-bore/2)', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': 'spacing',
            'y': '-row_y',
            'z': 0},
           {'id': 'cut3', 'op': 'cut', 'a': 'cut2', 'b': 'profile3'},
           {'id': 'profile4',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['bore/2', -1],
                       ['bore/2', 'thickness-taper_depth'],
                       ['taper_mouth/2+(taper_mouth/2-bore/2)/taper_depth', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': 0,
            'y': 'center_y',
            'z': 0},
           {'id': 'cut4', 'op': 'cut', 'a': 'cut3', 'b': 'profile4'}],
 'final': 'cut4'}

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
p = {'width': 100.0, 'depth': 62.0, 'thickness': 12.0, 'spacing': 30.0, 'row_y': 14.0, 'center_y': -11.0, 'bore': 6.0, 'head': 13.0, 'seat_depth': 4.0, 'taper_mouth': 16.0, 'taper_depth': 3.0}

s0 = cq.Solid.makeBox(p['width'], p['depth'], p['thickness'], (((-p['width']) / 2.0), ((-p['depth']) / 2.0), 0.0))
s1 = profile_solid('revolve', [[[0.0, -1.0], [(p['bore'] / 2.0), -1.0], [(p['bore'] / 2.0), (p['thickness'] - p['seat_depth'])], [(p['head'] / 2.0), (p['thickness'] - p['seat_depth'])], [(p['head'] / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, ((-p['spacing']), p['row_y'], 0.0))
s2 = s0.cut(s1)
s3 = profile_solid('revolve', [[[0.0, -1.0], [(p['bore'] / 2.0), -1.0], [(p['bore'] / 2.0), (p['thickness'] - p['seat_depth'])], [(p['head'] / 2.0), (p['thickness'] - p['seat_depth'])], [(p['head'] / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, (p['spacing'], p['row_y'], 0.0))
s4 = s2.cut(s3)
s5 = profile_solid('revolve', [[[0.0, -1.0], [(p['bore'] / 2.0), -1.0], [(p['bore'] / 2.0), (p['thickness'] - ((p['head'] / 2.0) - (p['bore'] / 2.0)))], [((p['head'] / 2.0) + (((p['head'] / 2.0) - (p['bore'] / 2.0)) / ((p['head'] / 2.0) - (p['bore'] / 2.0)))), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, ((-p['spacing']), (-p['row_y']), 0.0))
s6 = s4.cut(s5)
s7 = profile_solid('revolve', [[[0.0, -1.0], [(p['bore'] / 2.0), -1.0], [(p['bore'] / 2.0), (p['thickness'] - ((p['head'] / 2.0) - (p['bore'] / 2.0)))], [((p['head'] / 2.0) + (((p['head'] / 2.0) - (p['bore'] / 2.0)) / ((p['head'] / 2.0) - (p['bore'] / 2.0)))), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, (p['spacing'], (-p['row_y']), 0.0))
s8 = s6.cut(s7)
s9 = profile_solid('revolve', [[[0.0, -1.0], [(p['bore'] / 2.0), -1.0], [(p['bore'] / 2.0), (p['thickness'] - p['taper_depth'])], [((p['taper_mouth'] / 2.0) + (((p['taper_mouth'] / 2.0) - (p['bore'] / 2.0)) / p['taper_depth'])), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, (0.0, p['center_y'], 0.0))
s10 = s8.cut(s9)

result = cq.Workplane('XY').newObject([s10])
if 'show_object' in globals():
    show_object(result)
