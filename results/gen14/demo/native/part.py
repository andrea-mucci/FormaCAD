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
            'x': '(((width)*(-0.5)+(f1_left)*(1)+(0)))',
            'y': '(((depth)*(-0.5)+(f1_bottom)*(1)+(0)))',
            'z': 0},
           {'id': 'result2', 'op': 'cut', 'a': 'plate', 'b': 'tool1'},
           {'id': 'tool3',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['((f1_diameter)*(1)+(0))/2', -1],
                       ['((f1_diameter)*(1)+(0))/2', 'thickness-((f1_recess)*(1)+(0))'],
                       ['((f1_mouth)*(1)+(0))/2', 'thickness-((f1_recess)*(1)+(0))'],
                       ['((f1_mouth)*(1)+(0))/2', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': '(((((width)*(-0.5)+(f1_left)*(1)+(0)))*(1)+(f1_pitch_x)*(1)+(0)))',
            'y': '(((((depth)*(-0.5)+(f1_bottom)*(1)+(0)))*(1)+(0)))',
            'z': 0},
           {'id': 'result4', 'op': 'cut', 'a': 'result2', 'b': 'tool3'},
           {'id': 'tool5',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['((f1_diameter)*(1)+(0))/2', -1],
                       ['((f1_diameter)*(1)+(0))/2', 'thickness-((f1_recess)*(1)+(0))'],
                       ['((f1_mouth)*(1)+(0))/2', 'thickness-((f1_recess)*(1)+(0))'],
                       ['((f1_mouth)*(1)+(0))/2', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': '(((((width)*(-0.5)+(f1_left)*(1)+(0)))*(1)+(f1_pitch_x)*(2)+(0)))',
            'y': '(((((depth)*(-0.5)+(f1_bottom)*(1)+(0)))*(1)+(0)))',
            'z': 0},
           {'id': 'result6', 'op': 'cut', 'a': 'result4', 'b': 'tool5'},
           {'id': 'tool7',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['((f1_diameter)*(1)+(0))/2', -1],
                       ['((f1_diameter)*(1)+(0))/2', 'thickness-((f1_recess)*(1)+(0))'],
                       ['((f1_mouth)*(1)+(0))/2', 'thickness-((f1_recess)*(1)+(0))'],
                       ['((f1_mouth)*(1)+(0))/2', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': '(((((width)*(-0.5)+(f1_left)*(1)+(0)))*(1)+(0)))',
            'y': '(((((depth)*(-0.5)+(f1_bottom)*(1)+(0)))*(1)+(f1_pitch_y)*(1)+(0)))',
            'z': 0},
           {'id': 'result8', 'op': 'cut', 'a': 'result6', 'b': 'tool7'},
           {'id': 'tool9',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['((f1_diameter)*(1)+(0))/2', -1],
                       ['((f1_diameter)*(1)+(0))/2', 'thickness-((f1_recess)*(1)+(0))'],
                       ['((f1_mouth)*(1)+(0))/2', 'thickness-((f1_recess)*(1)+(0))'],
                       ['((f1_mouth)*(1)+(0))/2', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': '(((((width)*(-0.5)+(f1_left)*(1)+(0)))*(1)+(f1_pitch_x)*(1)+(0)))',
            'y': '(((((depth)*(-0.5)+(f1_bottom)*(1)+(0)))*(1)+(f1_pitch_y)*(1)+(0)))',
            'z': 0},
           {'id': 'result10', 'op': 'cut', 'a': 'result8', 'b': 'tool9'},
           {'id': 'tool11',
            'op': 'revolve',
            'plane': 'XZ',
            'angle': 360,
            'loops': [[[0, -1],
                       ['((f1_diameter)*(1)+(0))/2', -1],
                       ['((f1_diameter)*(1)+(0))/2', 'thickness-((f1_recess)*(1)+(0))'],
                       ['((f1_mouth)*(1)+(0))/2', 'thickness-((f1_recess)*(1)+(0))'],
                       ['((f1_mouth)*(1)+(0))/2', 'thickness+1'],
                       [0, 'thickness+1'],
                       [0, -1]]],
            'x': '(((((width)*(-0.5)+(f1_left)*(1)+(0)))*(1)+(f1_pitch_x)*(2)+(0)))',
            'y': '(((((depth)*(-0.5)+(f1_bottom)*(1)+(0)))*(1)+(f1_pitch_y)*(1)+(0)))',
            'z': 0},
           {'id': 'result12', 'op': 'cut', 'a': 'result10', 'b': 'tool11'},
           {'id': 'tool13',
            'op': 'extrude',
            'loops': [[['(f7_x)-(f7_length-f7_width)/2', '(f7_y)-f7_width/2'],
                       ['(f7_x)+(f7_length-f7_width)/2', '(f7_y)-f7_width/2'],
                       ['(f7_x)+f7_length/2',
                        '(f7_y)',
                        '(f7_x)+(f7_length-f7_width)/2',
                        '(f7_y)+f7_width/2'],
                       ['(f7_x)-(f7_length-f7_width)/2', '(f7_y)+f7_width/2'],
                       ['(f7_x)-f7_length/2',
                        '(f7_y)',
                        '(f7_x)-(f7_length-f7_width)/2',
                        '(f7_y)-f7_width/2']]],
            'z': -1,
            'h': 'thickness+2'},
           {'id': 'result14', 'op': 'cut', 'a': 'result12', 'b': 'tool13'}],
 'final': 'result14',
 'frame_features': [{'kind': 'counterbore',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f1_x',
                     'y': 'f1_y',
                     'diameter': 'f1_diameter',
                     'mouth': 'f1_mouth',
                     'recess': 'f1_recess'},
                    {'kind': 'counterbore',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f2_x',
                     'y': 'f2_y',
                     'diameter': 'f2_diameter',
                     'mouth': 'f2_mouth',
                     'recess': 'f2_recess'},
                    {'kind': 'counterbore',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f3_x',
                     'y': 'f3_y',
                     'diameter': 'f3_diameter',
                     'mouth': 'f3_mouth',
                     'recess': 'f3_recess'},
                    {'kind': 'counterbore',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f4_x',
                     'y': 'f4_y',
                     'diameter': 'f4_diameter',
                     'mouth': 'f4_mouth',
                     'recess': 'f4_recess'},
                    {'kind': 'counterbore',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f5_x',
                     'y': 'f5_y',
                     'diameter': 'f5_diameter',
                     'mouth': 'f5_mouth',
                     'recess': 'f5_recess'},
                    {'kind': 'counterbore',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f6_x',
                     'y': 'f6_y',
                     'diameter': 'f6_diameter',
                     'mouth': 'f6_mouth',
                     'recess': 'f6_recess'},
                    {'kind': 'slot_x',
                     'mirror': 'none',
                     'x_from': 'center',
                     'y_from': 'center',
                     'x': 'f7_x',
                     'y': 'f7_y',
                     'length': 'f7_length',
                     'width': 'f7_width'}],
 'relations': {'f1_x': {'terms': [{'source': 'width', 'scale': -0.5},
                                  {'source': 'f1_left', 'scale': 1}],
                        'offset': 0},
               'f1_y': {'terms': [{'source': 'depth', 'scale': -0.5},
                                  {'source': 'f1_bottom', 'scale': 1}],
                        'offset': 0},
               'f2_diameter': {'source': 'f1_diameter', 'scale': 1, 'offset': 0},
               'f2_mouth': {'source': 'f1_mouth', 'scale': 1, 'offset': 0},
               'f2_recess': {'source': 'f1_recess', 'scale': 1, 'offset': 0},
               'f3_diameter': {'source': 'f1_diameter', 'scale': 1, 'offset': 0},
               'f3_mouth': {'source': 'f1_mouth', 'scale': 1, 'offset': 0},
               'f3_recess': {'source': 'f1_recess', 'scale': 1, 'offset': 0},
               'f4_diameter': {'source': 'f1_diameter', 'scale': 1, 'offset': 0},
               'f4_mouth': {'source': 'f1_mouth', 'scale': 1, 'offset': 0},
               'f4_recess': {'source': 'f1_recess', 'scale': 1, 'offset': 0},
               'f5_diameter': {'source': 'f1_diameter', 'scale': 1, 'offset': 0},
               'f5_mouth': {'source': 'f1_mouth', 'scale': 1, 'offset': 0},
               'f5_recess': {'source': 'f1_recess', 'scale': 1, 'offset': 0},
               'f6_diameter': {'source': 'f1_diameter', 'scale': 1, 'offset': 0},
               'f6_mouth': {'source': 'f1_mouth', 'scale': 1, 'offset': 0},
               'f6_recess': {'source': 'f1_recess', 'scale': 1, 'offset': 0},
               'f2_x': {'terms': [{'source': 'f1_x', 'scale': 1},
                                  {'source': 'f1_pitch_x', 'scale': 1}],
                        'offset': 0},
               'f2_y': {'source': 'f1_y', 'scale': 1, 'offset': 0},
               'f3_x': {'terms': [{'source': 'f1_x', 'scale': 1},
                                  {'source': 'f1_pitch_x', 'scale': 2}],
                        'offset': 0},
               'f3_y': {'source': 'f1_y', 'scale': 1, 'offset': 0},
               'f4_x': {'source': 'f1_x', 'scale': 1, 'offset': 0},
               'f4_y': {'terms': [{'source': 'f1_y', 'scale': 1},
                                  {'source': 'f1_pitch_y', 'scale': 1}],
                        'offset': 0},
               'f5_x': {'terms': [{'source': 'f1_x', 'scale': 1},
                                  {'source': 'f1_pitch_x', 'scale': 1}],
                        'offset': 0},
               'f5_y': {'terms': [{'source': 'f1_y', 'scale': 1},
                                  {'source': 'f1_pitch_y', 'scale': 1}],
                        'offset': 0},
               'f6_x': {'terms': [{'source': 'f1_x', 'scale': 1},
                                  {'source': 'f1_pitch_x', 'scale': 2}],
                        'offset': 0},
               'f6_y': {'terms': [{'source': 'f1_y', 'scale': 1},
                                  {'source': 'f1_pitch_y', 'scale': 1}],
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

import cadquery as cq

# Edit p and rerun. Lengths use mm and sweep angles use degrees.
p = {'width': 160.0, 'depth': 100.0, 'thickness': 10.0, 'f1_left': 25.0, 'f1_bottom': 20.0, 'f1_diameter': 5.0, 'f1_mouth': 10.0, 'f1_recess': 3.0, 'f1_pitch_x': 52.0, 'f1_pitch_y': 60.0, 'f7_x': 0.0, 'f7_y': 0.0, 'f7_length': 30.0, 'f7_width': 7.0}

s0 = cq.Solid.makeBox(p['width'], p['depth'], p['thickness'], (((-p['width']) / 2.0), ((-p['depth']) / 2.0), 0.0))
s1 = profile_solid('revolve', [[[0.0, -1.0], [(p['f1_diameter'] / 2.0), -1.0], [(p['f1_diameter'] / 2.0), (p['thickness'] - p['f1_recess'])], [(p['f1_mouth'] / 2.0), (p['thickness'] - p['f1_recess'])], [(p['f1_mouth'] / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, ((((p['width'] * (-0.5)) + (p['f1_left'] * 1.0)) + 0.0), (((p['depth'] * (-0.5)) + (p['f1_bottom'] * 1.0)) + 0.0), 0.0))
s2 = s0.cut(s1)
s3 = profile_solid('revolve', [[[0.0, -1.0], [(((p['f1_diameter'] * 1.0) + 0.0) / 2.0), -1.0], [(((p['f1_diameter'] * 1.0) + 0.0) / 2.0), (p['thickness'] - ((p['f1_recess'] * 1.0) + 0.0))], [(((p['f1_mouth'] * 1.0) + 0.0) / 2.0), (p['thickness'] - ((p['f1_recess'] * 1.0) + 0.0))], [(((p['f1_mouth'] * 1.0) + 0.0) / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, (((((((p['width'] * (-0.5)) + (p['f1_left'] * 1.0)) + 0.0) * 1.0) + (p['f1_pitch_x'] * 1.0)) + 0.0), (((((p['depth'] * (-0.5)) + (p['f1_bottom'] * 1.0)) + 0.0) * 1.0) + 0.0), 0.0))
s4 = s2.cut(s3)
s5 = profile_solid('revolve', [[[0.0, -1.0], [(((p['f1_diameter'] * 1.0) + 0.0) / 2.0), -1.0], [(((p['f1_diameter'] * 1.0) + 0.0) / 2.0), (p['thickness'] - ((p['f1_recess'] * 1.0) + 0.0))], [(((p['f1_mouth'] * 1.0) + 0.0) / 2.0), (p['thickness'] - ((p['f1_recess'] * 1.0) + 0.0))], [(((p['f1_mouth'] * 1.0) + 0.0) / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, (((((((p['width'] * (-0.5)) + (p['f1_left'] * 1.0)) + 0.0) * 1.0) + (p['f1_pitch_x'] * 2.0)) + 0.0), (((((p['depth'] * (-0.5)) + (p['f1_bottom'] * 1.0)) + 0.0) * 1.0) + 0.0), 0.0))
s6 = s4.cut(s5)
s7 = profile_solid('revolve', [[[0.0, -1.0], [(((p['f1_diameter'] * 1.0) + 0.0) / 2.0), -1.0], [(((p['f1_diameter'] * 1.0) + 0.0) / 2.0), (p['thickness'] - ((p['f1_recess'] * 1.0) + 0.0))], [(((p['f1_mouth'] * 1.0) + 0.0) / 2.0), (p['thickness'] - ((p['f1_recess'] * 1.0) + 0.0))], [(((p['f1_mouth'] * 1.0) + 0.0) / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, ((((((p['width'] * (-0.5)) + (p['f1_left'] * 1.0)) + 0.0) * 1.0) + 0.0), ((((((p['depth'] * (-0.5)) + (p['f1_bottom'] * 1.0)) + 0.0) * 1.0) + (p['f1_pitch_y'] * 1.0)) + 0.0), 0.0))
s8 = s6.cut(s7)
s9 = profile_solid('revolve', [[[0.0, -1.0], [(((p['f1_diameter'] * 1.0) + 0.0) / 2.0), -1.0], [(((p['f1_diameter'] * 1.0) + 0.0) / 2.0), (p['thickness'] - ((p['f1_recess'] * 1.0) + 0.0))], [(((p['f1_mouth'] * 1.0) + 0.0) / 2.0), (p['thickness'] - ((p['f1_recess'] * 1.0) + 0.0))], [(((p['f1_mouth'] * 1.0) + 0.0) / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, (((((((p['width'] * (-0.5)) + (p['f1_left'] * 1.0)) + 0.0) * 1.0) + (p['f1_pitch_x'] * 1.0)) + 0.0), ((((((p['depth'] * (-0.5)) + (p['f1_bottom'] * 1.0)) + 0.0) * 1.0) + (p['f1_pitch_y'] * 1.0)) + 0.0), 0.0))
s10 = s8.cut(s9)
s11 = profile_solid('revolve', [[[0.0, -1.0], [(((p['f1_diameter'] * 1.0) + 0.0) / 2.0), -1.0], [(((p['f1_diameter'] * 1.0) + 0.0) / 2.0), (p['thickness'] - ((p['f1_recess'] * 1.0) + 0.0))], [(((p['f1_mouth'] * 1.0) + 0.0) / 2.0), (p['thickness'] - ((p['f1_recess'] * 1.0) + 0.0))], [(((p['f1_mouth'] * 1.0) + 0.0) / 2.0), (p['thickness'] + 1.0)], [0.0, (p['thickness'] + 1.0)], [0.0, -1.0]]], 'XZ', 360.0, (((((((p['width'] * (-0.5)) + (p['f1_left'] * 1.0)) + 0.0) * 1.0) + (p['f1_pitch_x'] * 2.0)) + 0.0), ((((((p['depth'] * (-0.5)) + (p['f1_bottom'] * 1.0)) + 0.0) * 1.0) + (p['f1_pitch_y'] * 1.0)) + 0.0), 0.0))
s12 = s10.cut(s11)
s13 = profile_solid('extrude', [[[(p['f7_x'] - ((p['f7_length'] - p['f7_width']) / 2.0)), (p['f7_y'] - (p['f7_width'] / 2.0))], [(p['f7_x'] + ((p['f7_length'] - p['f7_width']) / 2.0)), (p['f7_y'] - (p['f7_width'] / 2.0))], [(p['f7_x'] + (p['f7_length'] / 2.0)), p['f7_y'], (p['f7_x'] + ((p['f7_length'] - p['f7_width']) / 2.0)), (p['f7_y'] + (p['f7_width'] / 2.0))], [(p['f7_x'] - ((p['f7_length'] - p['f7_width']) / 2.0)), (p['f7_y'] + (p['f7_width'] / 2.0))], [(p['f7_x'] - (p['f7_length'] / 2.0)), p['f7_y'], (p['f7_x'] - ((p['f7_length'] - p['f7_width']) / 2.0)), (p['f7_y'] - (p['f7_width'] / 2.0))]]], 'XY', (p['thickness'] + 2.0), (0, 0, -1.0))
s14 = s12.cut(s13)

result = cq.Workplane('XY').newObject([s14])
if 'show_object' in globals():
    show_object(result)
