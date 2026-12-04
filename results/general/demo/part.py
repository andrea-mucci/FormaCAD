CAD_GRAPH = {'nodes': [{'id': 'plate',
            'op': 'box',
            'x': '-width/2',
            'y': '-depth/2',
            'z': 0,
            'w': 'width',
            'd': 'depth',
            'h': 'thickness'},
           {'id': 'tool1',
            'op': 'tilted_cylinder',
            'x': '(f1_x)',
            'y': '(f1_y)',
            'z': 'thickness',
            'axis': 'x',
            'angle': 'f1_angle',
            'r': 'f1_diameter/2',
            'reach': '2*thickness+f1_diameter/2+1'},
           {'id': 'result2', 'op': 'cut', 'a': 'plate', 'b': 'tool1'},
           {'id': 'tool3',
            'op': 'tilted_cylinder',
            'x': '(f1_x)',
            'y': '-(f1_y)',
            'z': 'thickness',
            'axis': 'x',
            'angle': '-f1_angle',
            'r': 'f1_diameter/2',
            'reach': '2*thickness+f1_diameter/2+1'},
           {'id': 'result4', 'op': 'cut', 'a': 'result2', 'b': 'tool3'},
           {'id': 'tool5',
            'op': 'cylinder',
            'x': '(f2_x)',
            'y': '(f2_y)',
            'z': 'thickness',
            'r': 'f2_diameter/2',
            'h': 'f2_height'},
           {'id': 'result6', 'op': 'union', 'a': 'result4', 'b': 'tool5'},
           {'id': 'tool7',
            'op': 'cylinder',
            'x': '(f2_x)',
            'y': '(f2_y)',
            'z': -1,
            'r': 'f2_bore/2',
            'h': 'thickness+f2_height-(-1)+1'},
           {'id': 'result8', 'op': 'cut', 'a': 'result6', 'b': 'tool7'},
           {'id': 'tool9',
            'op': 'cylinder',
            'x': '(width/2-(f3_x))',
            'y': '(f3_y)',
            'z': 'thickness',
            'r': 'f3_diameter/2',
            'h': 'f3_height'},
           {'id': 'result10', 'op': 'union', 'a': 'result8', 'b': 'tool9'},
           {'id': 'tool11',
            'op': 'cylinder',
            'x': '(width/2-(f3_x))',
            'y': '(f3_y)',
            'z': 'thickness+f3_height-f3_recess',
            'r': 'f2_bore/2',
            'h': 'thickness+f3_height-(thickness+f3_height-f3_recess)+1'},
           {'id': 'result12', 'op': 'cut', 'a': 'result10', 'b': 'tool11'}],
 'final': 'result12'}

import cadquery as cq

# Edit p and rerun. Lengths use mm and sweep angles use degrees.
p = {'width': 180.0, 'depth': 120.0, 'thickness': 14.0, 'f1_x': -50.0, 'f1_y': 30.0, 'f1_diameter': 7.0, 'f1_angle': 20.0, 'f2_x': 0.0, 'f2_y': 0.0, 'f2_diameter': 26.0, 'f2_height': 10.0, 'f2_bore': 8.0, 'f3_x': 30.0, 'f3_y': 0.0, 'f3_diameter': 24.0, 'f3_height': 12.0, 'f3_recess': 9.0}

s0 = cq.Solid.makeBox(p['width'], p['depth'], p['thickness'], (((-p['width']) / 2.0), ((-p['depth']) / 2.0), 0.0))
s1 = cq.Solid.makeCylinder((p['f1_diameter'] / 2.0),2*(((2.0 * p['thickness']) + (p['f1_diameter'] / 2.0)) + 1.0),(0,0,-(((2.0 * p['thickness']) + (p['f1_diameter'] / 2.0)) + 1.0))).rotate((0,0,0),(1, 0, 0),p['f1_angle']).translate((p['f1_x'], p['f1_y'], p['thickness']))
s2 = s0.cut(s1)
s3 = cq.Solid.makeCylinder((p['f1_diameter'] / 2.0),2*(((2.0 * p['thickness']) + (p['f1_diameter'] / 2.0)) + 1.0),(0,0,-(((2.0 * p['thickness']) + (p['f1_diameter'] / 2.0)) + 1.0))).rotate((0,0,0),(1, 0, 0),(-p['f1_angle'])).translate((p['f1_x'], (-p['f1_y']), p['thickness']))
s4 = s2.cut(s3)
s5 = cq.Solid.makeCylinder((p['f2_diameter'] / 2.0), p['f2_height'], (p['f2_x'], p['f2_y'], p['thickness']))
s6 = s4.fuse(s5)
s7 = cq.Solid.makeCylinder((p['f2_bore'] / 2.0), (((p['thickness'] + p['f2_height']) - (-1.0)) + 1.0), (p['f2_x'], p['f2_y'], -1.0))
s8 = s6.cut(s7)
s9 = cq.Solid.makeCylinder((p['f3_diameter'] / 2.0), p['f3_height'], (((p['width'] / 2.0) - p['f3_x']), p['f3_y'], p['thickness']))
s10 = s8.fuse(s9)
s11 = cq.Solid.makeCylinder((p['f2_bore'] / 2.0), (((p['thickness'] + p['f3_height']) - ((p['thickness'] + p['f3_height']) - p['f3_recess'])) + 1.0), (((p['width'] / 2.0) - p['f3_x']), p['f3_y'], ((p['thickness'] + p['f3_height']) - p['f3_recess'])))
s12 = s10.cut(s11)

result = cq.Workplane('XY').newObject([s12])
if 'show_object' in globals():
    show_object(result)
