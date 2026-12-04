CAD_GRAPH = {'nodes': [{'id': 'plate',
            'op': 'box',
            'x': '-width/2',
            'y': '-depth/2',
            'z': 0,
            'w': 'width',
            'd': 'depth',
            'h': 'thickness'},
           {'id': 'tool1',
            'op': 'cylinder',
            'x': '(f1_x)',
            'y': '(f1_y)',
            'z': -1,
            'r': 'f1_diameter/2',
            'h': 'thickness+2'},
           {'id': 'result2', 'op': 'cut', 'a': 'plate', 'b': 'tool1'},
           {'id': 'tool3',
            'op': 'extrude',
            'loops': [[['((((f1_x)*(0.5)+(f3_x)*(0.5)+(-2.0))))-f2_length/2',
                        '((((f1_y)*(1)+(0))))-f2_width/2'],
                       ['((((f1_x)*(0.5)+(f3_x)*(0.5)+(-2.0))))+f2_length/2',
                        '((((f1_y)*(1)+(0))))-f2_width/2'],
                       ['((((f1_x)*(0.5)+(f3_x)*(0.5)+(-2.0))))+f2_length/2',
                        '((((f1_y)*(1)+(0))))+f2_width/2'],
                       ['((((f1_x)*(0.5)+(f3_x)*(0.5)+(-2.0))))-f2_length/2',
                        '((((f1_y)*(1)+(0))))+f2_width/2'],
                       ['((((f1_x)*(0.5)+(f3_x)*(0.5)+(-2.0))))-f2_length/2',
                        '((((f1_y)*(1)+(0))))-f2_width/2']]],
            'z': -1,
            'h': 'thickness+2'},
           {'id': 'result4', 'op': 'cut', 'a': 'result2', 'b': 'tool3'},
           {'id': 'tool5',
            'op': 'cylinder',
            'x': '(f3_x)',
            'y': '(((((f1_y)*(1)+(0)))*(-1)+(0)))',
            'z': 'thickness-f3_recess',
            'r': 'f3_diameter/2',
            'h': 'f3_recess+1'},
           {'id': 'result6', 'op': 'cut', 'a': 'result4', 'b': 'tool5'},
           {'id': 'tool7',
            'op': 'cylinder',
            'x': '(f4_x)',
            'y': '(((((((f1_y)*(1)+(0)))*(-1)+(0)))*(1)+(0)))',
            'z': 'thickness',
            'r': '((f1_diameter)*(2)+(1.0))/2',
            'h': 'f4_height'},
           {'id': 'result8', 'op': 'union', 'a': 'result6', 'b': 'tool7'}],
 'final': 'result8',
 'frame_features': [{'kind': 'hole',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f1_x',
                     'y': 'f1_y',
                     'diameter': 'f1_diameter'},
                    {'kind': 'rectangle',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f2_x',
                     'y': 'f2_y',
                     'length': 'f2_length',
                     'width': 'f2_width'},
                    {'kind': 'pocket',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f3_x',
                     'y': 'f3_y',
                     'diameter': 'f3_diameter',
                     'recess': 'f3_recess'},
                    {'kind': 'boss',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f4_x',
                     'y': 'f4_y',
                     'diameter': 'f4_diameter',
                     'height': 'f4_height'}],
 'relations': {'f2_x': {'terms': [{'source': 'f1_x', 'scale': 0.5},
                                  {'source': 'f3_x', 'scale': 0.5}],
                        'offset': -2.0},
               'f2_y': {'source': 'f1_y', 'scale': 1, 'offset': 0},
               'f4_diameter': {'source': 'f1_diameter', 'scale': 2, 'offset': 1.0},
               'f3_y': {'source': 'f2_y', 'scale': -1, 'offset': 0},
               'f4_y': {'source': 'f3_y', 'scale': 1, 'offset': 0}}}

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
p = {'width': 154.0, 'depth': 74.0, 'thickness': 10.0, 'f1_x': -55.0, 'f1_y': -12.0, 'f1_diameter': 10.0, 'f2_length': 18.0, 'f2_width': 12.0, 'f3_x': 20.0, 'f3_diameter': 16.0, 'f3_recess': 9.5, 'f4_x': 55.0, 'f4_height': 6.0}

s0 = cq.Solid.makeBox(p['width'], p['depth'], p['thickness'], (((-p['width']) / 2.0), ((-p['depth']) / 2.0), 0.0))
s1 = cq.Solid.makeCylinder((p['f1_diameter'] / 2.0), (p['thickness'] + 2.0), (p['f1_x'], p['f1_y'], -1.0))
s2 = s0.cut(s1)
s3 = profile_solid('extrude', [[[((((p['f1_x'] * 0.5) + (p['f3_x'] * 0.5)) + (-2.0)) - (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) - (p['f2_width'] / 2.0))], [((((p['f1_x'] * 0.5) + (p['f3_x'] * 0.5)) + (-2.0)) + (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) - (p['f2_width'] / 2.0))], [((((p['f1_x'] * 0.5) + (p['f3_x'] * 0.5)) + (-2.0)) + (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) + (p['f2_width'] / 2.0))], [((((p['f1_x'] * 0.5) + (p['f3_x'] * 0.5)) + (-2.0)) - (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) + (p['f2_width'] / 2.0))], [((((p['f1_x'] * 0.5) + (p['f3_x'] * 0.5)) + (-2.0)) - (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) - (p['f2_width'] / 2.0))]]], 'XY', (p['thickness'] + 2.0), (0, 0, -1.0))
s4 = s2.cut(s3)
s5 = cq.Solid.makeCylinder((p['f3_diameter'] / 2.0), (p['f3_recess'] + 1.0), (p['f3_x'], ((((p['f1_y'] * 1.0) + 0.0) * (-1.0)) + 0.0), (p['thickness'] - p['f3_recess'])))
s6 = s4.cut(s5)
s7 = cq.Solid.makeCylinder((((p['f1_diameter'] * 2.0) + 1.0) / 2.0), p['f4_height'], (p['f4_x'], ((((((p['f1_y'] * 1.0) + 0.0) * (-1.0)) + 0.0) * 1.0) + 0.0), p['thickness']))
s8 = s6.fuse(s7)

result = cq.Workplane('XY').newObject([s8])
if 'show_object' in globals():
    show_object(result)
