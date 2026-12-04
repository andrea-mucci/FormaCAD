CAD_GRAPH = {'nodes': [{'id': 'plate',
            'op': 'box',
            'x': '-width/2',
            'y': '-depth/2',
            'z': 0,
            'w': 'width',
            'd': 'depth',
            'h': 'thickness'},
           {'id': 'finished_plate',
            'op': 'fillet',
            'a': 'plate',
            'size': 'finish_size',
            'selector': '|Z'},
           {'id': 'tool2',
            'op': 'extrude',
            'loops': [[['((f1_x))-f1_length/2', '((f1_y))-f1_width/2'],
                       ['((f1_x))+f1_length/2', '((f1_y))-f1_width/2'],
                       ['((f1_x))+f1_length/2', '((f1_y))+f1_width/2'],
                       ['((f1_x))-f1_length/2', '((f1_y))+f1_width/2'],
                       ['((f1_x))-f1_length/2', '((f1_y))-f1_width/2']]],
            'z': -1,
            'h': 'thickness+2'},
           {'id': 'result3', 'op': 'cut', 'a': 'finished_plate', 'b': 'tool2'},
           {'id': 'tool4',
            'op': 'extrude',
            'loops': [[['((((f1_x)*(1)+(pitch_x)*(1)+(0))))-f1_length/2',
                        '((f1_y))-f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(1)+(0))))+f1_length/2',
                        '((f1_y))-f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(1)+(0))))+f1_length/2',
                        '((f1_y))+f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(1)+(0))))-f1_length/2',
                        '((f1_y))+f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(1)+(0))))-f1_length/2',
                        '((f1_y))-f1_width/2']]],
            'z': -1,
            'h': 'thickness+2'},
           {'id': 'result5', 'op': 'cut', 'a': 'result3', 'b': 'tool4'},
           {'id': 'tool6',
            'op': 'extrude',
            'loops': [[['((((f1_x)*(1)+(pitch_x)*(2)+(0))))-f1_length/2',
                        '((f1_y))-f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(2)+(0))))+f1_length/2',
                        '((f1_y))-f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(2)+(0))))+f1_length/2',
                        '((f1_y))+f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(2)+(0))))-f1_length/2',
                        '((f1_y))+f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(2)+(0))))-f1_length/2',
                        '((f1_y))-f1_width/2']]],
            'z': -1,
            'h': 'thickness+2'},
           {'id': 'result7', 'op': 'cut', 'a': 'result5', 'b': 'tool6'},
           {'id': 'tool8',
            'op': 'extrude',
            'loops': [[['((f1_x))-f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))-f1_width/2'],
                       ['((f1_x))+f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))-f1_width/2'],
                       ['((f1_x))+f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))+f1_width/2'],
                       ['((f1_x))-f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))+f1_width/2'],
                       ['((f1_x))-f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))-f1_width/2']]],
            'z': -1,
            'h': 'thickness+2'},
           {'id': 'result9', 'op': 'cut', 'a': 'result7', 'b': 'tool8'},
           {'id': 'tool10',
            'op': 'extrude',
            'loops': [[['((((f1_x)*(1)+(pitch_x)*(1)+(0))))-f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))-f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(1)+(0))))+f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))-f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(1)+(0))))+f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))+f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(1)+(0))))-f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))+f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(1)+(0))))-f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))-f1_width/2']]],
            'z': -1,
            'h': 'thickness+2'},
           {'id': 'result11', 'op': 'cut', 'a': 'result9', 'b': 'tool10'},
           {'id': 'tool12',
            'op': 'extrude',
            'loops': [[['((((f1_x)*(1)+(pitch_x)*(2)+(0))))-f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))-f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(2)+(0))))+f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))-f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(2)+(0))))+f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))+f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(2)+(0))))-f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))+f1_width/2'],
                       ['((((f1_x)*(1)+(pitch_x)*(2)+(0))))-f1_length/2',
                        '((((f1_y)*(1)+(pitch_y)*(1)+(0))))-f1_width/2']]],
            'z': -1,
            'h': 'thickness+2'},
           {'id': 'result13', 'op': 'cut', 'a': 'result11', 'b': 'tool12'}],
 'final': 'result13',
 'frame_features': [{'kind': 'rectangle',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f1_x',
                     'y': 'f1_y',
                     'length': 'f1_length',
                     'width': 'f1_width'},
                    {'kind': 'rectangle',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f2_x',
                     'y': 'f1_y',
                     'length': 'f1_length',
                     'width': 'f1_width'},
                    {'kind': 'rectangle',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f3_x',
                     'y': 'f1_y',
                     'length': 'f1_length',
                     'width': 'f1_width'},
                    {'kind': 'rectangle',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f1_x',
                     'y': 'f4_y',
                     'length': 'f1_length',
                     'width': 'f1_width'},
                    {'kind': 'rectangle',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f5_x',
                     'y': 'f5_y',
                     'length': 'f1_length',
                     'width': 'f1_width'},
                    {'kind': 'rectangle',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f6_x',
                     'y': 'f6_y',
                     'length': 'f1_length',
                     'width': 'f1_width'}],
 'plate_finish': {'kind': 'fillet', 'edges': 'vertical', 'size': 'finish_size'},
 'relations': {'f2_x': {'terms': [{'source': 'f1_x', 'scale': 1},
                                  {'source': 'pitch_x', 'scale': 1}],
                        'offset': 0},
               'f3_x': {'terms': [{'source': 'f1_x', 'scale': 1},
                                  {'source': 'pitch_x', 'scale': 2}],
                        'offset': 0},
               'f4_y': {'terms': [{'source': 'f1_y', 'scale': 1},
                                  {'source': 'pitch_y', 'scale': 1}],
                        'offset': 0},
               'f5_x': {'terms': [{'source': 'f1_x', 'scale': 1},
                                  {'source': 'pitch_x', 'scale': 1}],
                        'offset': 0},
               'f5_y': {'terms': [{'source': 'f1_y', 'scale': 1},
                                  {'source': 'pitch_y', 'scale': 1}],
                        'offset': 0},
               'f6_x': {'terms': [{'source': 'f1_x', 'scale': 1},
                                  {'source': 'pitch_x', 'scale': 2}],
                        'offset': 0},
               'f6_y': {'terms': [{'source': 'f1_y', 'scale': 1},
                                  {'source': 'pitch_y', 'scale': 1}],
                        'offset': 0}}}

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

def finish_solid(base, op, size, selector):
    solid = base.Solids()[0]
    edges = solid.Edges()
    if selector == "|Z":
        edges = [
            e for e in edges if e.geomType() == "LINE" and abs(abs(e.tangentAt().z) - 1) < 1e-10
        ]
    elif selector in (">Z", "<Z"):
        z = (max if selector == ">Z" else min)(e.Center().z for e in edges)
        edges = [e for e in edges if abs(e.Center().z - z) <= 1e-7]
    elif selector != "all":
        raise ValueError("unsupported finish selector")
    if not edges or size <= 0:
        raise ValueError("empty edge selection or invalid finish size")
    shape = solid.fillet(size, edges) if op == "fillet" else solid.chamfer(size, None, edges)
    if (
        not shape.isValid()
        or len(shape.Solids()) != 1
        or abs(shape.Volume() - solid.Volume()) <= 1e-10 * solid.Volume()
    ):
        raise ValueError("invalid or ineffective finish")
    return shape

import cadquery as cq

# Edit p and rerun. Lengths use mm and sweep angles use degrees.
p = {'width': 160.0, 'depth': 120.0, 'thickness': 10.0, 'f1_x': -40.0, 'f1_y': -20.0, 'f1_length': 20.0, 'f1_width': 12.0, 'pitch_x': 40.0, 'pitch_y': 40.0, 'finish_size': 4.0}

s0 = cq.Solid.makeBox(p['width'], p['depth'], p['thickness'], (((-p['width']) / 2.0), ((-p['depth']) / 2.0), 0.0))
s1 = finish_solid(s0, 'fillet', p['finish_size'], '|Z')
s2 = profile_solid('extrude', [[[(p['f1_x'] - (p['f1_length'] / 2.0)), (p['f1_y'] - (p['f1_width'] / 2.0))], [(p['f1_x'] + (p['f1_length'] / 2.0)), (p['f1_y'] - (p['f1_width'] / 2.0))], [(p['f1_x'] + (p['f1_length'] / 2.0)), (p['f1_y'] + (p['f1_width'] / 2.0))], [(p['f1_x'] - (p['f1_length'] / 2.0)), (p['f1_y'] + (p['f1_width'] / 2.0))], [(p['f1_x'] - (p['f1_length'] / 2.0)), (p['f1_y'] - (p['f1_width'] / 2.0))]]], 'XY', (p['thickness'] + 2.0), (0, 0, -1.0))
s3 = s1.cut(s2)
s4 = profile_solid('extrude', [[[((((p['f1_x'] * 1.0) + (p['pitch_x'] * 1.0)) + 0.0) - (p['f1_length'] / 2.0)), (p['f1_y'] - (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 1.0)) + 0.0) + (p['f1_length'] / 2.0)), (p['f1_y'] - (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 1.0)) + 0.0) + (p['f1_length'] / 2.0)), (p['f1_y'] + (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 1.0)) + 0.0) - (p['f1_length'] / 2.0)), (p['f1_y'] + (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 1.0)) + 0.0) - (p['f1_length'] / 2.0)), (p['f1_y'] - (p['f1_width'] / 2.0))]]], 'XY', (p['thickness'] + 2.0), (0, 0, -1.0))
s5 = s3.cut(s4)
s6 = profile_solid('extrude', [[[((((p['f1_x'] * 1.0) + (p['pitch_x'] * 2.0)) + 0.0) - (p['f1_length'] / 2.0)), (p['f1_y'] - (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 2.0)) + 0.0) + (p['f1_length'] / 2.0)), (p['f1_y'] - (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 2.0)) + 0.0) + (p['f1_length'] / 2.0)), (p['f1_y'] + (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 2.0)) + 0.0) - (p['f1_length'] / 2.0)), (p['f1_y'] + (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 2.0)) + 0.0) - (p['f1_length'] / 2.0)), (p['f1_y'] - (p['f1_width'] / 2.0))]]], 'XY', (p['thickness'] + 2.0), (0, 0, -1.0))
s7 = s5.cut(s6)
s8 = profile_solid('extrude', [[[(p['f1_x'] - (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) - (p['f1_width'] / 2.0))], [(p['f1_x'] + (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) - (p['f1_width'] / 2.0))], [(p['f1_x'] + (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) + (p['f1_width'] / 2.0))], [(p['f1_x'] - (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) + (p['f1_width'] / 2.0))], [(p['f1_x'] - (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) - (p['f1_width'] / 2.0))]]], 'XY', (p['thickness'] + 2.0), (0, 0, -1.0))
s9 = s7.cut(s8)
s10 = profile_solid('extrude', [[[((((p['f1_x'] * 1.0) + (p['pitch_x'] * 1.0)) + 0.0) - (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) - (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 1.0)) + 0.0) + (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) - (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 1.0)) + 0.0) + (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) + (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 1.0)) + 0.0) - (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) + (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 1.0)) + 0.0) - (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) - (p['f1_width'] / 2.0))]]], 'XY', (p['thickness'] + 2.0), (0, 0, -1.0))
s11 = s9.cut(s10)
s12 = profile_solid('extrude', [[[((((p['f1_x'] * 1.0) + (p['pitch_x'] * 2.0)) + 0.0) - (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) - (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 2.0)) + 0.0) + (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) - (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 2.0)) + 0.0) + (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) + (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 2.0)) + 0.0) - (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) + (p['f1_width'] / 2.0))], [((((p['f1_x'] * 1.0) + (p['pitch_x'] * 2.0)) + 0.0) - (p['f1_length'] / 2.0)), ((((p['f1_y'] * 1.0) + (p['pitch_y'] * 1.0)) + 0.0) - (p['f1_width'] / 2.0))]]], 'XY', (p['thickness'] + 2.0), (0, 0, -1.0))
s13 = s11.cut(s12)

result = cq.Workplane('XY').newObject([s13])
if 'show_object' in globals():
    show_object(result)
