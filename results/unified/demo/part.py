CAD_GRAPH = {'nodes': [{'id': 'plate',
            'op': 'box',
            'x': '-width/2',
            'y': '-depth/2',
            'z': 0,
            'w': 'width',
            'd': 'depth',
            'h': 'thickness'},
           {'id': 'tool1',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['f1_diameter/2', -1],
                       ['f1_diameter/2', 'thickness-f1_recess'],
                       ['f1_mouth/2', 'thickness-f1_recess'],
                       ['f1_mouth/2', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': '(f1_x-width/2)',
            'y': '(f1_y-depth/2)',
            'z': 0},
           {'id': 'result2', 'op': 'cut', 'a': 'plate', 'b': 'tool1'},
           {'id': 'tool3',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['f1_diameter/2', -1],
                       ['f1_diameter/2', 'thickness-f1_recess'],
                       ['f1_mouth/2', 'thickness-f1_recess'],
                       ['f1_mouth/2', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': '(f1_x-width/2)',
            'y': '-(f1_y-depth/2)',
            'z': 0},
           {'id': 'result4', 'op': 'cut', 'a': 'result2', 'b': 'tool3'},
           {'id': 'tool5',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['f1_diameter/2', -1],
                       ['f1_diameter/2', 'thickness-f1_recess'],
                       ['f1_mouth/2', 'thickness-f1_recess'],
                       ['f1_mouth/2', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': '-(f1_x-width/2)',
            'y': '(f1_y-depth/2)',
            'z': 0},
           {'id': 'result6', 'op': 'cut', 'a': 'result4', 'b': 'tool5'},
           {'id': 'tool7',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['f1_diameter/2', -1],
                       ['f1_diameter/2', 'thickness-f1_recess'],
                       ['f1_mouth/2', 'thickness-f1_recess'],
                       ['f1_mouth/2', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': '-(f1_x-width/2)',
            'y': '-(f1_y-depth/2)',
            'z': 0},
           {'id': 'result8', 'op': 'cut', 'a': 'result6', 'b': 'tool7'},
           {'id': 'tool9',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['f1_diameter/2', -1],
                       ['f1_diameter/2', 'thickness-(f1_mouth/2-f1_diameter/2)'],
                       ['f1_mouth/2+(f1_mouth/2-f1_diameter/2)/(f1_mouth/2-f1_diameter/2)',
                        'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': '(f2_x)',
            'y': '(f2_y)',
            'z': 0},
           {'id': 'result10', 'op': 'cut', 'a': 'result8', 'b': 'tool9'},
           {'id': 'tool11',
            'op': 'extrude',
            'loops': [[['(f3_x)-(f3_length-f3_width)/2', '(f3_y)-f3_width/2'],
                       ['(f3_x)+(f3_length-f3_width)/2', '(f3_y)-f3_width/2'],
                       ['(f3_x)+f3_length/2',
                        '(f3_y)',
                        '(f3_x)+(f3_length-f3_width)/2',
                        '(f3_y)+f3_width/2'],
                       ['(f3_x)-(f3_length-f3_width)/2', '(f3_y)+f3_width/2'],
                       ['(f3_x)-f3_length/2',
                        '(f3_y)',
                        '(f3_x)-(f3_length-f3_width)/2',
                        '(f3_y)-f3_width/2']]],
            'z': -1,
            'h': 'thickness+2'},
           {'id': 'result12', 'op': 'cut', 'a': 'result10', 'b': 'tool11'},
           {'id': 'tool13',
            'op': 'cylinder',
            'x': '(f4_x)',
            'y': '(f4_y)',
            'z': 'thickness',
            'r': 'f4_diameter/2',
            'h': 'f4_height'},
           {'id': 'result14', 'op': 'union', 'a': 'result12', 'b': 'tool13'},
           {'id': 'tool15',
            'op': 'cylinder',
            'x': '-(f4_x)',
            'y': '(f4_y)',
            'z': 'thickness',
            'r': 'f4_diameter/2',
            'h': 'f4_height'},
           {'id': 'result16', 'op': 'union', 'a': 'result14', 'b': 'tool15'}],
 'final': 'result16'}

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
p = {'width': 140.0, 'depth': 90.0, 'thickness': 12.0, 'f1_x': 15.0, 'f1_y': 14.0, 'f1_diameter': 6.0, 'f1_mouth': 12.0, 'f1_recess': 4.0, 'f2_x': 0.0, 'f2_y': 20.0, 'f3_x': 0.0, 'f3_y': -20.0, 'f3_length': 38.0, 'f3_width': 8.0, 'f4_x': 42.0, 'f4_y': 0.0, 'f4_diameter': 16.0, 'f4_height': 6.0}

s0 = cq.Solid.makeBox(p['width'], p['depth'], p['thickness'], (((-p['width']) / 2.0), ((-p['depth']) / 2.0), 0.0))
s1 = profile_solid('revolve', [[[0.0, -1.0], [(p['f1_diameter'] / 2.0), -1.0], [(p['f1_diameter'] / 2.0), (p['thickness'] - p['f1_recess'])], [(p['f1_mouth'] / 2.0), (p['thickness'] - p['f1_recess'])], [(p['f1_mouth'] / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, ((p['f1_x'] - (p['width'] / 2.0)), (p['f1_y'] - (p['depth'] / 2.0)), 0.0))
s2 = s0.cut(s1)
s3 = profile_solid('revolve', [[[0.0, -1.0], [(p['f1_diameter'] / 2.0), -1.0], [(p['f1_diameter'] / 2.0), (p['thickness'] - p['f1_recess'])], [(p['f1_mouth'] / 2.0), (p['thickness'] - p['f1_recess'])], [(p['f1_mouth'] / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, ((p['f1_x'] - (p['width'] / 2.0)), (-(p['f1_y'] - (p['depth'] / 2.0))), 0.0))
s4 = s2.cut(s3)
s5 = profile_solid('revolve', [[[0.0, -1.0], [(p['f1_diameter'] / 2.0), -1.0], [(p['f1_diameter'] / 2.0), (p['thickness'] - p['f1_recess'])], [(p['f1_mouth'] / 2.0), (p['thickness'] - p['f1_recess'])], [(p['f1_mouth'] / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, ((-(p['f1_x'] - (p['width'] / 2.0))), (p['f1_y'] - (p['depth'] / 2.0)), 0.0))
s6 = s4.cut(s5)
s7 = profile_solid('revolve', [[[0.0, -1.0], [(p['f1_diameter'] / 2.0), -1.0], [(p['f1_diameter'] / 2.0), (p['thickness'] - p['f1_recess'])], [(p['f1_mouth'] / 2.0), (p['thickness'] - p['f1_recess'])], [(p['f1_mouth'] / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, ((-(p['f1_x'] - (p['width'] / 2.0))), (-(p['f1_y'] - (p['depth'] / 2.0))), 0.0))
s8 = s6.cut(s7)
s9 = profile_solid('revolve', [[[0.0, -1.0], [(p['f1_diameter'] / 2.0), -1.0], [(p['f1_diameter'] / 2.0), (p['thickness'] - ((p['f1_mouth'] / 2.0) - (p['f1_diameter'] / 2.0)))], [((p['f1_mouth'] / 2.0) + (((p['f1_mouth'] / 2.0) - (p['f1_diameter'] / 2.0)) / ((p['f1_mouth'] / 2.0) - (p['f1_diameter'] / 2.0)))), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, (p['f2_x'], p['f2_y'], 0.0))
s10 = s8.cut(s9)
s11 = profile_solid('extrude', [[[(p['f3_x'] - ((p['f3_length'] - p['f3_width']) / 2.0)), (p['f3_y'] - (p['f3_width'] / 2.0))], [(p['f3_x'] + ((p['f3_length'] - p['f3_width']) / 2.0)), (p['f3_y'] - (p['f3_width'] / 2.0))], [(p['f3_x'] + (p['f3_length'] / 2.0)), p['f3_y'], (p['f3_x'] + ((p['f3_length'] - p['f3_width']) / 2.0)), (p['f3_y'] + (p['f3_width'] / 2.0))], [(p['f3_x'] - ((p['f3_length'] - p['f3_width']) / 2.0)), (p['f3_y'] + (p['f3_width'] / 2.0))], [(p['f3_x'] - (p['f3_length'] / 2.0)), p['f3_y'], (p['f3_x'] - ((p['f3_length'] - p['f3_width']) / 2.0)), (p['f3_y'] - (p['f3_width'] / 2.0))]]], 'XY', (p['thickness'] + 2.0), (0, 0, -1.0))
s12 = s10.cut(s11)
s13 = cq.Solid.makeCylinder((p['f4_diameter'] / 2.0), p['f4_height'], (p['f4_x'], p['f4_y'], p['thickness']))
s14 = s12.fuse(s13)
s15 = cq.Solid.makeCylinder((p['f4_diameter'] / 2.0), p['f4_height'], ((-p['f4_x']), p['f4_y'], p['thickness']))
s16 = s14.fuse(s15)

result = cq.Workplane('XY').newObject([s16])
if 'show_object' in globals():
    show_object(result)
