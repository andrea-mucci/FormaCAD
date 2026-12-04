CAD_GRAPH = {'nodes': [{'id': 'plate',
            'op': 'extrude',
            'loops': [[['-width/2', '-depth/2'],
                       ['width/2', '-depth/2'],
                       ['width/2', 'depth/2'],
                       ['-width/2', 'depth/2'],
                       ['-width/2', '-depth/2']],
                      [['(x-width/2)+diameter/2', '(y-depth/2)'],
                       ['(x-width/2)',
                        '(y-depth/2)+diameter/2',
                        '(x-width/2)-diameter/2',
                        '(y-depth/2)'],
                       ['(x-width/2)',
                        '(y-depth/2)-diameter/2',
                        '(x-width/2)+diameter/2',
                        '(y-depth/2)']],
                      [['(x-width/2)+diameter/2', '-(y-depth/2)'],
                       ['(x-width/2)',
                        '-(y-depth/2)+diameter/2',
                        '(x-width/2)-diameter/2',
                        '-(y-depth/2)'],
                       ['(x-width/2)',
                        '-(y-depth/2)-diameter/2',
                        '(x-width/2)+diameter/2',
                        '-(y-depth/2)']],
                      [['-(x-width/2)+diameter/2', '(y-depth/2)'],
                       ['-(x-width/2)',
                        '(y-depth/2)+diameter/2',
                        '-(x-width/2)-diameter/2',
                        '(y-depth/2)'],
                       ['-(x-width/2)',
                        '(y-depth/2)-diameter/2',
                        '-(x-width/2)+diameter/2',
                        '(y-depth/2)']],
                      [['-(x-width/2)+diameter/2', '-(y-depth/2)'],
                       ['-(x-width/2)',
                        '-(y-depth/2)+diameter/2',
                        '-(x-width/2)-diameter/2',
                        '-(y-depth/2)'],
                       ['-(x-width/2)',
                        '-(y-depth/2)-diameter/2',
                        '-(x-width/2)+diameter/2',
                        '-(y-depth/2)']]],
            'z': 0,
            'h': 'thickness'}],
 'final': 'plate'}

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
p = {'width': 120.0, 'depth': 80.0, 'thickness': 8.0, 'diameter': 7.0, 'x': 15.0, 'y': 12.0}

s0 = profile_solid('extrude', [[[((-p['width']) / 2.0), ((-p['depth']) / 2.0)], [(p['width'] / 2.0), ((-p['depth']) / 2.0)], [(p['width'] / 2.0), (p['depth'] / 2.0)], [((-p['width']) / 2.0), (p['depth'] / 2.0)], [((-p['width']) / 2.0), ((-p['depth']) / 2.0)]], [[((p['x'] - (p['width'] / 2.0)) + (p['diameter'] / 2.0)), (p['y'] - (p['depth'] / 2.0))], [(p['x'] - (p['width'] / 2.0)), ((p['y'] - (p['depth'] / 2.0)) + (p['diameter'] / 2.0)), ((p['x'] - (p['width'] / 2.0)) - (p['diameter'] / 2.0)), (p['y'] - (p['depth'] / 2.0))], [(p['x'] - (p['width'] / 2.0)), ((p['y'] - (p['depth'] / 2.0)) - (p['diameter'] / 2.0)), ((p['x'] - (p['width'] / 2.0)) + (p['diameter'] / 2.0)), (p['y'] - (p['depth'] / 2.0))]], [[((p['x'] - (p['width'] / 2.0)) + (p['diameter'] / 2.0)), (-(p['y'] - (p['depth'] / 2.0)))], [(p['x'] - (p['width'] / 2.0)), ((-(p['y'] - (p['depth'] / 2.0))) + (p['diameter'] / 2.0)), ((p['x'] - (p['width'] / 2.0)) - (p['diameter'] / 2.0)), (-(p['y'] - (p['depth'] / 2.0)))], [(p['x'] - (p['width'] / 2.0)), ((-(p['y'] - (p['depth'] / 2.0))) - (p['diameter'] / 2.0)), ((p['x'] - (p['width'] / 2.0)) + (p['diameter'] / 2.0)), (-(p['y'] - (p['depth'] / 2.0)))]], [[((-(p['x'] - (p['width'] / 2.0))) + (p['diameter'] / 2.0)), (p['y'] - (p['depth'] / 2.0))], [(-(p['x'] - (p['width'] / 2.0))), ((p['y'] - (p['depth'] / 2.0)) + (p['diameter'] / 2.0)), ((-(p['x'] - (p['width'] / 2.0))) - (p['diameter'] / 2.0)), (p['y'] - (p['depth'] / 2.0))], [(-(p['x'] - (p['width'] / 2.0))), ((p['y'] - (p['depth'] / 2.0)) - (p['diameter'] / 2.0)), ((-(p['x'] - (p['width'] / 2.0))) + (p['diameter'] / 2.0)), (p['y'] - (p['depth'] / 2.0))]], [[((-(p['x'] - (p['width'] / 2.0))) + (p['diameter'] / 2.0)), (-(p['y'] - (p['depth'] / 2.0)))], [(-(p['x'] - (p['width'] / 2.0))), ((-(p['y'] - (p['depth'] / 2.0))) + (p['diameter'] / 2.0)), ((-(p['x'] - (p['width'] / 2.0))) - (p['diameter'] / 2.0)), (-(p['y'] - (p['depth'] / 2.0)))], [(-(p['x'] - (p['width'] / 2.0))), ((-(p['y'] - (p['depth'] / 2.0))) - (p['diameter'] / 2.0)), ((-(p['x'] - (p['width'] / 2.0))) + (p['diameter'] / 2.0)), (-(p['y'] - (p['depth'] / 2.0)))]]], 'XY', p['thickness'], (0, 0, 0.0))

result = cq.Workplane('XY').newObject([s0])
if 'show_object' in globals():
    show_object(result)
