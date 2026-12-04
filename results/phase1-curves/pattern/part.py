CAD_GRAPH = {'nodes': [{'id': 'n1',
            'op': 'box',
            'x': '(0-(width/2))',
            'y': '(0-(width/2))',
            'z': '(0-(thickness/2))',
            'w': 'width',
            'd': 'width',
            'h': 'thickness'},
           {'id': 'n2',
            'op': 'cylinder',
            'x': '(0+(pitch_radius*1.0))',
            'y': '(0+(pitch_radius*0))',
            'z': '((0-(thickness/2))-1)',
            'r': '(diameter/2)',
            'h': '((thickness+1)+1)'},
           {'id': 'n3', 'op': 'cut', 'a': 'n1', 'b': 'n2'},
           {'id': 'n4',
            'op': 'cylinder',
            'x': '(0+(pitch_radius*0.5000000000000001))',
            'y': '(0+(pitch_radius*0.8660254037844386))',
            'z': '((0-(thickness/2))-1)',
            'r': '(diameter/2)',
            'h': '((thickness+1)+1)'},
           {'id': 'n5', 'op': 'cut', 'a': 'n3', 'b': 'n4'},
           {'id': 'n6',
            'op': 'cylinder',
            'x': '(0+(pitch_radius*-0.4999999999999998))',
            'y': '(0+(pitch_radius*0.8660254037844387))',
            'z': '((0-(thickness/2))-1)',
            'r': '(diameter/2)',
            'h': '((thickness+1)+1)'},
           {'id': 'n7', 'op': 'cut', 'a': 'n5', 'b': 'n6'},
           {'id': 'n8',
            'op': 'cylinder',
            'x': '(0+(pitch_radius*-1.0))',
            'y': '(0+(pitch_radius*1.2246467991473532e-16))',
            'z': '((0-(thickness/2))-1)',
            'r': '(diameter/2)',
            'h': '((thickness+1)+1)'},
           {'id': 'n9', 'op': 'cut', 'a': 'n7', 'b': 'n8'},
           {'id': 'n10',
            'op': 'cylinder',
            'x': '(0+(pitch_radius*-0.5000000000000004))',
            'y': '(0+(pitch_radius*-0.8660254037844384))',
            'z': '((0-(thickness/2))-1)',
            'r': '(diameter/2)',
            'h': '((thickness+1)+1)'},
           {'id': 'n11', 'op': 'cut', 'a': 'n9', 'b': 'n10'},
           {'id': 'n12',
            'op': 'cylinder',
            'x': '(0+(pitch_radius*0.5000000000000001))',
            'y': '(0+(pitch_radius*-0.8660254037844386))',
            'z': '((0-(thickness/2))-1)',
            'r': '(diameter/2)',
            'h': '((thickness+1)+1)'},
           {'id': 'n13', 'op': 'cut', 'a': 'n11', 'b': 'n12'},
           {'id': 'n14', 'op': 'chamfer', 'a': 'n13', 'size': 'bevel', 'selector': '>Z'},
           {'id': 'n15', 'op': 'fillet', 'a': 'n14', 'size': 'rounding', 'selector': '<Z'}],
 'final': 'n15'}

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
p = {'width': 80.0, 'thickness': 8.0, 'pitch_radius': 26.0, 'diameter': 6.0, 'bevel': 0.8, 'rounding': 1.2}

s0 = cq.Solid.makeBox(p['width'], p['width'], p['thickness'], ((0.0 - (p['width'] / 2.0)), (0.0 - (p['width'] / 2.0)), (0.0 - (p['thickness'] / 2.0))))
s1 = cq.Solid.makeCylinder((p['diameter'] / 2.0), ((p['thickness'] + 1.0) + 1.0), ((0.0 + (p['pitch_radius'] * 1.0)), (0.0 + (p['pitch_radius'] * 0.0)), ((0.0 - (p['thickness'] / 2.0)) - 1.0)))
s2 = s0.cut(s1)
s3 = cq.Solid.makeCylinder((p['diameter'] / 2.0), ((p['thickness'] + 1.0) + 1.0), ((0.0 + (p['pitch_radius'] * 0.5000000000000001)), (0.0 + (p['pitch_radius'] * 0.8660254037844386)), ((0.0 - (p['thickness'] / 2.0)) - 1.0)))
s4 = s2.cut(s3)
s5 = cq.Solid.makeCylinder((p['diameter'] / 2.0), ((p['thickness'] + 1.0) + 1.0), ((0.0 + (p['pitch_radius'] * (-0.4999999999999998))), (0.0 + (p['pitch_radius'] * 0.8660254037844387)), ((0.0 - (p['thickness'] / 2.0)) - 1.0)))
s6 = s4.cut(s5)
s7 = cq.Solid.makeCylinder((p['diameter'] / 2.0), ((p['thickness'] + 1.0) + 1.0), ((0.0 + (p['pitch_radius'] * (-1.0))), (0.0 + (p['pitch_radius'] * 1.2246467991473532e-16)), ((0.0 - (p['thickness'] / 2.0)) - 1.0)))
s8 = s6.cut(s7)
s9 = cq.Solid.makeCylinder((p['diameter'] / 2.0), ((p['thickness'] + 1.0) + 1.0), ((0.0 + (p['pitch_radius'] * (-0.5000000000000004))), (0.0 + (p['pitch_radius'] * (-0.8660254037844384))), ((0.0 - (p['thickness'] / 2.0)) - 1.0)))
s10 = s8.cut(s9)
s11 = cq.Solid.makeCylinder((p['diameter'] / 2.0), ((p['thickness'] + 1.0) + 1.0), ((0.0 + (p['pitch_radius'] * 0.5000000000000001)), (0.0 + (p['pitch_radius'] * (-0.8660254037844386))), ((0.0 - (p['thickness'] / 2.0)) - 1.0)))
s12 = s10.cut(s11)
s13 = finish_solid(s12, 'chamfer', p['bevel'], '>Z')
s14 = finish_solid(s13, 'fillet', p['rounding'], '<Z')

result = cq.Workplane('XY').newObject([s14])
if 'show_object' in globals():
    show_object(result)
