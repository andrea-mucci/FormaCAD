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
            'op': 'cylinder',
            'x': '(f2_x)',
            'y': '(((f1_y)*(-1)+(0)))',
            'z': -1,
            'r': '((f1_diameter)*(1)+(0))/2',
            'h': 'thickness+2'},
           {'id': 'result4', 'op': 'cut', 'a': 'result2', 'b': 'tool3'},
           {'id': 'tool5',
            'op': 'extrude',
            'loops': [[['((((f1_x)*(0.5)+(f4_x)*(0.5)+(0))))-f3_length/2',
                        '((f3_y))-f3_width/2'],
                       ['((((f1_x)*(0.5)+(f4_x)*(0.5)+(0))))+f3_length/2',
                        '((f3_y))-f3_width/2'],
                       ['((((f1_x)*(0.5)+(f4_x)*(0.5)+(0))))+f3_length/2',
                        '((f3_y))+f3_width/2'],
                       ['((((f1_x)*(0.5)+(f4_x)*(0.5)+(0))))-f3_length/2',
                        '((f3_y))+f3_width/2'],
                       ['((((f1_x)*(0.5)+(f4_x)*(0.5)+(0))))-f3_length/2',
                        '((f3_y))-f3_width/2']]],
            'z': -1,
            'h': 'thickness+2'},
           {'id': 'result6', 'op': 'cut', 'a': 'result4', 'b': 'tool5'},
           {'id': 'tool7',
            'op': 'cylinder',
            'x': '(f4_x)',
            'y': '(f4_y)',
            'z': 'thickness',
            'r': '((f1_diameter)*(2)+(2))/2',
            'h': 'f4_height'},
           {'id': 'result8', 'op': 'union', 'a': 'result6', 'b': 'tool7'},
           {'id': 'tool9',
            'op': 'cylinder',
            'x': '(((f4_x)*(1)+(0)))',
            'y': '(((f4_y)*(-1)+(0)))',
            'z': 'thickness',
            'r': '((((f1_diameter)*(2)+(2)))*(1)+(0))/2',
            'h': '((f4_height)*(1)+(0))'},
           {'id': 'result10', 'op': 'union', 'a': 'result8', 'b': 'tool9'},
           {'id': 'tool11',
            'op': 'cylinder',
            'x': '(((f4_x)*(0.5)+(f7_x)*(0.5)+(0)))',
            'y': '(f6_y)',
            'z': 'thickness-f6_recess',
            'r': '((((((f1_diameter)*(2)+(2)))*(1)+(0)))*(1)+(2))/2',
            'h': 'f6_recess+1'},
           {'id': 'result12', 'op': 'cut', 'a': 'result10', 'b': 'tool11'},
           {'id': 'tool13',
            'op': 'cylinder',
            'x': '(f7_x)',
            'y': '(((f1_y)*(1)+(0)))',
            'z': -1,
            'r': '((f1_diameter)*(1)+(0))/2',
            'h': 'thickness+2'},
           {'id': 'result14', 'op': 'cut', 'a': 'result12', 'b': 'tool13'},
           {'id': 'tool15',
            'op': 'cylinder',
            'x': '(((f7_x)*(1)+(0)))',
            'y': '(((((f1_y)*(-1)+(0)))*(1)+(0)))',
            'z': -1,
            'r': '((f1_diameter)*(1)+(0))/2',
            'h': 'thickness+2'},
           {'id': 'result16', 'op': 'cut', 'a': 'result14', 'b': 'tool15'}],
 'final': 'result16',
 'frame_features': [{'kind': 'hole',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f1_x',
                     'y': 'f1_y',
                     'diameter': 'f1_diameter'},
                    {'kind': 'hole',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f2_x',
                     'y': 'f2_y',
                     'diameter': 'f2_diameter'},
                    {'kind': 'rectangle',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f3_x',
                     'y': 'f3_y',
                     'length': 'f3_length',
                     'width': 'f3_width'},
                    {'kind': 'boss',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f4_x',
                     'y': 'f4_y',
                     'diameter': 'f4_diameter',
                     'height': 'f4_height'},
                    {'kind': 'boss',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f5_x',
                     'y': 'f5_y',
                     'diameter': 'f5_diameter',
                     'height': 'f5_height'},
                    {'kind': 'pocket',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f6_x',
                     'y': 'f6_y',
                     'diameter': 'f6_diameter',
                     'recess': 'f6_recess'},
                    {'kind': 'hole',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f7_x',
                     'y': 'f7_y',
                     'diameter': 'f7_diameter'},
                    {'kind': 'hole',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f8_x',
                     'y': 'f8_y',
                     'diameter': 'f8_diameter'}],
 'relations': {'f2_diameter': {'source': 'f1_diameter', 'scale': 1, 'offset': 0},
               'f2_y': {'source': 'f1_y', 'scale': -1, 'offset': 0},
               'f3_x': {'terms': [{'source': 'f1_x', 'scale': 0.5},
                                  {'source': 'f4_x', 'scale': 0.5}],
                        'offset': 0},
               'f4_diameter': {'source': 'f1_diameter', 'scale': 2, 'offset': 2},
               'f5_height': {'source': 'f4_height', 'scale': 1, 'offset': 0},
               'f5_x': {'source': 'f4_x', 'scale': 1, 'offset': 0},
               'f5_y': {'source': 'f4_y', 'scale': -1, 'offset': 0},
               'f6_x': {'terms': [{'source': 'f4_x', 'scale': 0.5},
                                  {'source': 'f7_x', 'scale': 0.5}],
                        'offset': 0},
               'f7_diameter': {'source': 'f1_diameter', 'scale': 1, 'offset': 0},
               'f7_y': {'source': 'f1_y', 'scale': 1, 'offset': 0},
               'f8_diameter': {'source': 'f1_diameter', 'scale': 1, 'offset': 0},
               'f8_x': {'source': 'f7_x', 'scale': 1, 'offset': 0},
               'f5_diameter': {'source': 'f4_diameter', 'scale': 1, 'offset': 0},
               'f8_y': {'source': 'f2_y', 'scale': 1, 'offset': 0},
               'f6_diameter': {'source': 'f5_diameter', 'scale': 1, 'offset': 2}}}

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
p = {'width': 210.0, 'depth': 96.0, 'thickness': 12.0, 'f1_x': -80.0, 'f1_y': 28.0, 'f1_diameter': 12.0, 'f2_x': -80.0, 'f3_y': 0.0, 'f3_length': 30.0, 'f3_width': 18.0, 'f4_x': 4.0, 'f4_y': 24.0, 'f4_height': 7.0, 'f6_y': 0.0, 'f6_recess': 11.5, 'f7_x': 82.0}

s0 = cq.Solid.makeBox(p['width'], p['depth'], p['thickness'], (((-p['width']) / 2.0), ((-p['depth']) / 2.0), 0.0))
s1 = cq.Solid.makeCylinder((p['f1_diameter'] / 2.0), (p['thickness'] + 2.0), (p['f1_x'], p['f1_y'], -1.0))
s2 = s0.cut(s1)
s3 = cq.Solid.makeCylinder((((p['f1_diameter'] * 1.0) + 0.0) / 2.0), (p['thickness'] + 2.0), (p['f2_x'], ((p['f1_y'] * (-1.0)) + 0.0), -1.0))
s4 = s2.cut(s3)
s5 = profile_solid('extrude', [[[((((p['f1_x'] * 0.5) + (p['f4_x'] * 0.5)) + 0.0) - (p['f3_length'] / 2.0)), (p['f3_y'] - (p['f3_width'] / 2.0))], [((((p['f1_x'] * 0.5) + (p['f4_x'] * 0.5)) + 0.0) + (p['f3_length'] / 2.0)), (p['f3_y'] - (p['f3_width'] / 2.0))], [((((p['f1_x'] * 0.5) + (p['f4_x'] * 0.5)) + 0.0) + (p['f3_length'] / 2.0)), (p['f3_y'] + (p['f3_width'] / 2.0))], [((((p['f1_x'] * 0.5) + (p['f4_x'] * 0.5)) + 0.0) - (p['f3_length'] / 2.0)), (p['f3_y'] + (p['f3_width'] / 2.0))], [((((p['f1_x'] * 0.5) + (p['f4_x'] * 0.5)) + 0.0) - (p['f3_length'] / 2.0)), (p['f3_y'] - (p['f3_width'] / 2.0))]]], 'XY', (p['thickness'] + 2.0), (0, 0, -1.0))
s6 = s4.cut(s5)
s7 = cq.Solid.makeCylinder((((p['f1_diameter'] * 2.0) + 2.0) / 2.0), p['f4_height'], (p['f4_x'], p['f4_y'], p['thickness']))
s8 = s6.fuse(s7)
s9 = cq.Solid.makeCylinder((((((p['f1_diameter'] * 2.0) + 2.0) * 1.0) + 0.0) / 2.0), ((p['f4_height'] * 1.0) + 0.0), (((p['f4_x'] * 1.0) + 0.0), ((p['f4_y'] * (-1.0)) + 0.0), p['thickness']))
s10 = s8.fuse(s9)
s11 = cq.Solid.makeCylinder((((((((p['f1_diameter'] * 2.0) + 2.0) * 1.0) + 0.0) * 1.0) + 2.0) / 2.0), (p['f6_recess'] + 1.0), ((((p['f4_x'] * 0.5) + (p['f7_x'] * 0.5)) + 0.0), p['f6_y'], (p['thickness'] - p['f6_recess'])))
s12 = s10.cut(s11)
s13 = cq.Solid.makeCylinder((((p['f1_diameter'] * 1.0) + 0.0) / 2.0), (p['thickness'] + 2.0), (p['f7_x'], ((p['f1_y'] * 1.0) + 0.0), -1.0))
s14 = s12.cut(s13)
s15 = cq.Solid.makeCylinder((((p['f1_diameter'] * 1.0) + 0.0) / 2.0), (p['thickness'] + 2.0), (((p['f7_x'] * 1.0) + 0.0), ((((p['f1_y'] * (-1.0)) + 0.0) * 1.0) + 0.0), -1.0))
s16 = s14.cut(s15)

result = cq.Workplane('XY').newObject([s16])
if 'show_object' in globals():
    show_object(result)
