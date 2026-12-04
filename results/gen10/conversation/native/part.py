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
            'loops': [[['((((f1_x)*(0.5)+(f3_x)*(0.5)+(2.0))))-f2_length/2',
                        '((((f1_y)*(1)+(0))))-f2_width/2'],
                       ['((((f1_x)*(0.5)+(f3_x)*(0.5)+(2.0))))+f2_length/2',
                        '((((f1_y)*(1)+(0))))-f2_width/2'],
                       ['((((f1_x)*(0.5)+(f3_x)*(0.5)+(2.0))))+f2_length/2',
                        '((((f1_y)*(1)+(0))))+f2_width/2'],
                       ['((((f1_x)*(0.5)+(f3_x)*(0.5)+(2.0))))-f2_length/2',
                        '((((f1_y)*(1)+(0))))+f2_width/2'],
                       ['((((f1_x)*(0.5)+(f3_x)*(0.5)+(2.0))))-f2_length/2',
                        '((((f1_y)*(1)+(0))))-f2_width/2']]],
            'z': -1,
            'h': 'thickness+2'},
           {'id': 'result4', 'op': 'cut', 'a': 'result2', 'b': 'tool3'},
           {'id': 'tool5',
            'op': 'cylinder',
            'x': '(f3_x)',
            'y': '(((((f1_y)*(1)+(0)))*(-1)+(2.0)))',
            'z': 'thickness',
            'r': '((f1_diameter)*(2)+(1.0))/2',
            'h': 'f3_height'},
           {'id': 'result6', 'op': 'union', 'a': 'result4', 'b': 'tool5'}],
 'final': 'result6',
 'frame_features': [{'diameter': 'f1_diameter',
                     'kind': 'hole',
                     'mirror': 'none',
                     'x': 'f1_x',
                     'x_from': 'center',
                     'y': 'f1_y',
                     'y_from': 'center'},
                    {'kind': 'rectangle',
                     'length': 'f2_length',
                     'mirror': 'none',
                     'width': 'f2_width',
                     'x': 'f2_x',
                     'x_from': 'center',
                     'y': 'f2_y',
                     'y_from': 'center'},
                    {'diameter': 'f3_diameter',
                     'height': 'f3_height',
                     'kind': 'boss',
                     'mirror': 'none',
                     'x': 'f3_x',
                     'x_from': 'center',
                     'y': 'f3_y',
                     'y_from': 'center'}],
 'relations': {'f2_x': {'terms': [{'source': 'f1_x', 'scale': 0.5},
                                  {'source': 'f3_x', 'scale': 0.5}],
                        'offset': 2.0},
               'f2_y': {'offset': 0, 'scale': 1, 'source': 'f1_y'},
               'f3_diameter': {'source': 'f1_diameter', 'scale': 2, 'offset': 1.0},
               'f3_y': {'source': 'f2_y', 'scale': -1, 'offset': 2.0}}}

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
p = {'depth': 78.0, 'f1_diameter': 10.0, 'f1_x': -36.0, 'f1_y': -11.7, 'f2_length': 18.0, 'f2_width': 12.0, 'f3_height': 5.0, 'f3_x': 36.0, 'thickness': 10.0, 'width': 146.0}

s0 = cq.Solid.makeBox(p['width'], p['depth'], p['thickness'], (((-p['width']) / 2.0), ((-p['depth']) / 2.0), 0.0))
s1 = cq.Solid.makeCylinder((p['f1_diameter'] / 2.0), (p['thickness'] + 2.0), (p['f1_x'], p['f1_y'], -1.0))
s2 = s0.cut(s1)
s3 = profile_solid('extrude', [[[((((p['f1_x'] * 0.5) + (p['f3_x'] * 0.5)) + 2.0) - (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) - (p['f2_width'] / 2.0))], [((((p['f1_x'] * 0.5) + (p['f3_x'] * 0.5)) + 2.0) + (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) - (p['f2_width'] / 2.0))], [((((p['f1_x'] * 0.5) + (p['f3_x'] * 0.5)) + 2.0) + (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) + (p['f2_width'] / 2.0))], [((((p['f1_x'] * 0.5) + (p['f3_x'] * 0.5)) + 2.0) - (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) + (p['f2_width'] / 2.0))], [((((p['f1_x'] * 0.5) + (p['f3_x'] * 0.5)) + 2.0) - (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) - (p['f2_width'] / 2.0))]]], 'XY', (p['thickness'] + 2.0), (0, 0, -1.0))
s4 = s2.cut(s3)
s5 = cq.Solid.makeCylinder((((p['f1_diameter'] * 2.0) + 1.0) / 2.0), p['f3_height'], (p['f3_x'], ((((p['f1_y'] * 1.0) + 0.0) * (-1.0)) + 2.0), p['thickness']))
s6 = s4.fuse(s5)

result = cq.Workplane('XY').newObject([s6])
if 'show_object' in globals():
    show_object(result)
