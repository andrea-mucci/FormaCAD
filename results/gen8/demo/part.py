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
            'loops': [[['((f2_x))-f2_length/2', '((((f1_y)*(1)+(0))))-f2_width/2'],
                       ['((f2_x))+f2_length/2', '((((f1_y)*(1)+(0))))-f2_width/2'],
                       ['((f2_x))+f2_length/2', '((((f1_y)*(1)+(0))))+f2_width/2'],
                       ['((f2_x))-f2_length/2', '((((f1_y)*(1)+(0))))+f2_width/2'],
                       ['((f2_x))-f2_length/2', '((((f1_y)*(1)+(0))))-f2_width/2']]],
            'z': -1,
            'h': 'thickness+2'},
           {'id': 'result4', 'op': 'cut', 'a': 'result2', 'b': 'tool3'}],
 'final': 'result4',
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
                     'width': 'f2_width'}],
 'relations': {'f2_y': {'source': 'f1_y', 'scale': 1, 'offset': 0}}}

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
p = {'width': 124.0, 'depth': 72.0, 'thickness': 9.0, 'f1_diameter': 10.0, 'f1_x': -32.0, 'f1_y': 6.0, 'f2_x': 26.0, 'f2_length': 18.0, 'f2_width': 12.0}

s0 = cq.Solid.makeBox(p['width'], p['depth'], p['thickness'], (((-p['width']) / 2.0), ((-p['depth']) / 2.0), 0.0))
s1 = cq.Solid.makeCylinder((p['f1_diameter'] / 2.0), (p['thickness'] + 2.0), (p['f1_x'], p['f1_y'], -1.0))
s2 = s0.cut(s1)
s3 = profile_solid('extrude', [[[(p['f2_x'] - (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) - (p['f2_width'] / 2.0))], [(p['f2_x'] + (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) - (p['f2_width'] / 2.0))], [(p['f2_x'] + (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) + (p['f2_width'] / 2.0))], [(p['f2_x'] - (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) + (p['f2_width'] / 2.0))], [(p['f2_x'] - (p['f2_length'] / 2.0)), (((p['f1_y'] * 1.0) + 0.0) - (p['f2_width'] / 2.0))]]], 'XY', (p['thickness'] + 2.0), (0, 0, -1.0))
s4 = s2.cut(s3)

result = cq.Workplane('XY').newObject([s4])
if 'show_object' in globals():
    show_object(result)
