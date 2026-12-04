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
            'axis': 'xy',
            'x': '(f2_x)',
            'y': '(f2_y)',
            'z': 'thickness',
            'angle': 'f2_angle',
            'tilt': 'f2_tilt',
            'r': 'f2_diameter/2',
            'reach': '2*(thickness+f2_diameter/2)+1'},
           {'id': 'result2', 'op': 'cut', 'a': 'plate', 'b': 'tool1'},
           {'id': 'tool3',
            'op': 'cylinder',
            'x': '(f1_x-width/2)',
            'y': '(f1_y)',
            'z': 'thickness',
            'r': 'f1_diameter/2',
            'h': 'f1_height'},
           {'id': 'result4', 'op': 'union', 'a': 'result2', 'b': 'tool3'},
           {'id': 'tool5',
            'op': 'cylinder',
            'x': '-(f1_x-width/2)',
            'y': '(f1_y)',
            'z': 'thickness',
            'r': 'f1_diameter/2',
            'h': 'f1_height'},
           {'id': 'result6', 'op': 'union', 'a': 'result4', 'b': 'tool5'},
           {'id': 'tool7',
            'op': 'cylinder',
            'x': '(f1_x-width/2)+(f3_x)',
            'y': '(f1_y)+(f3_y)',
            'z': 'thickness+f1_height-f3_recess',
            'r': 'f3_diameter/2',
            'h': 'thickness+f1_height-(thickness+f1_height-f3_recess)+1'},
           {'id': 'result8', 'op': 'cut', 'a': 'result6', 'b': 'tool7'},
           {'id': 'tool9',
            'op': 'cylinder',
            'x': '-(f1_x-width/2)+-(f3_x)',
            'y': '(f1_y)+(f3_y)',
            'z': 'thickness+f1_height-f3_recess',
            'r': 'f3_diameter/2',
            'h': 'thickness+f1_height-(thickness+f1_height-f3_recess)+1'},
           {'id': 'result10', 'op': 'cut', 'a': 'result8', 'b': 'tool9'},
           {'id': 'tool11',
            'op': 'cylinder',
            'x': '(f1_x-width/2)+(f4_x)',
            'y': '(f1_y)+(f4_y)',
            'z': -1,
            'r': 'f4_diameter/2',
            'h': 'thickness+f1_height-(-1)+1'},
           {'id': 'result12', 'op': 'cut', 'a': 'result10', 'b': 'tool11'},
           {'id': 'tool13',
            'op': 'cylinder',
            'x': '-(f1_x-width/2)+-(f4_x)',
            'y': '(f1_y)+(f4_y)',
            'z': -1,
            'r': 'f4_diameter/2',
            'h': 'thickness+f1_height-(-1)+1'},
           {'id': 'result14', 'op': 'cut', 'a': 'result12', 'b': 'tool13'}],
 'final': 'result14',
 'frame_features': [{'kind': 'boss',
                     'x_from': 'left',
                     'y_from': 'center',
                     'mirror': 'x',
                     'x': 'f1_x',
                     'y': 'f1_y',
                     'diameter': 'f1_diameter',
                     'height': 'f1_height'},
                    {'kind': 'compound',
                     'x_from': 'center',
                     'y_from': 'center',
                     'mirror': 'none',
                     'x': 'f2_x',
                     'y': 'f2_y',
                     'diameter': 'f2_diameter',
                     'angle': 'f2_angle',
                     'tilt': 'f2_tilt'},
                    {'kind': 'boss_pocket',
                     'x_from': 'center',
                     'y_from': 'center',
                     'mirror': 'none',
                     'parent': 1,
                     'x': 'f3_x',
                     'y': 'f3_y',
                     'diameter': 'f3_diameter',
                     'recess': 'f3_recess'},
                    {'kind': 'boss_hole',
                     'x_from': 'center',
                     'y_from': 'center',
                     'mirror': 'none',
                     'parent': 1,
                     'x': 'f4_x',
                     'y': 'f4_y',
                     'diameter': 'f4_diameter'}]}

import cadquery as cq

# Edit p and rerun. Lengths use mm and sweep angles use degrees.
p = {'width': 200.0, 'depth': 120.0, 'thickness': 14.0, 'f1_x': 38.0, 'f1_y': 12.0, 'f1_diameter': 36.0, 'f1_height': 12.0, 'f2_x': 0.0, 'f2_y': -22.0, 'f2_diameter': 8.0, 'f2_angle': 20.0, 'f2_tilt': -15.0, 'f3_x': 6.0, 'f3_y': 0.0, 'f3_diameter': 9.0, 'f3_recess': 8.0, 'f4_x': -7.0, 'f4_y': 0.0, 'f4_diameter': 6.0}

s0 = cq.Solid.makeBox(p['width'], p['depth'], p['thickness'], (((-p['width']) / 2.0), ((-p['depth']) / 2.0), 0.0))
s1 = cq.Solid.makeCylinder((p['f2_diameter'] / 2.0),2*((2.0 * (p['thickness'] + (p['f2_diameter'] / 2.0))) + 1.0),(0,0,-((2.0 * (p['thickness'] + (p['f2_diameter'] / 2.0))) + 1.0))).rotate((0,0,0),(1, 0, 0),p['f2_angle']).rotate((0,0,0),(0, 1, 0),p['f2_tilt']).translate((p['f2_x'], p['f2_y'], p['thickness']))
s2 = s0.cut(s1)
s3 = cq.Solid.makeCylinder((p['f1_diameter'] / 2.0), p['f1_height'], ((p['f1_x'] - (p['width'] / 2.0)), p['f1_y'], p['thickness']))
s4 = s2.fuse(s3)
s5 = cq.Solid.makeCylinder((p['f1_diameter'] / 2.0), p['f1_height'], ((-(p['f1_x'] - (p['width'] / 2.0))), p['f1_y'], p['thickness']))
s6 = s4.fuse(s5)
s7 = cq.Solid.makeCylinder((p['f3_diameter'] / 2.0), (((p['thickness'] + p['f1_height']) - ((p['thickness'] + p['f1_height']) - p['f3_recess'])) + 1.0), (((p['f1_x'] - (p['width'] / 2.0)) + p['f3_x']), (p['f1_y'] + p['f3_y']), ((p['thickness'] + p['f1_height']) - p['f3_recess'])))
s8 = s6.cut(s7)
s9 = cq.Solid.makeCylinder((p['f3_diameter'] / 2.0), (((p['thickness'] + p['f1_height']) - ((p['thickness'] + p['f1_height']) - p['f3_recess'])) + 1.0), (((-(p['f1_x'] - (p['width'] / 2.0))) + (-p['f3_x'])), (p['f1_y'] + p['f3_y']), ((p['thickness'] + p['f1_height']) - p['f3_recess'])))
s10 = s8.cut(s9)
s11 = cq.Solid.makeCylinder((p['f4_diameter'] / 2.0), (((p['thickness'] + p['f1_height']) - (-1.0)) + 1.0), (((p['f1_x'] - (p['width'] / 2.0)) + p['f4_x']), (p['f1_y'] + p['f4_y']), -1.0))
s12 = s10.cut(s11)
s13 = cq.Solid.makeCylinder((p['f4_diameter'] / 2.0), (((p['thickness'] + p['f1_height']) - (-1.0)) + 1.0), (((-(p['f1_x'] - (p['width'] / 2.0))) + (-p['f4_x'])), (p['f1_y'] + p['f4_y']), -1.0))
s14 = s12.cut(s13)

result = cq.Workplane('XY').newObject([s14])
if 'show_object' in globals():
    show_object(result)
