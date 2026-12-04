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
            'z': 'thickness',
            'r': 'f1_diameter/2',
            'h': 'f1_height'},
           {'id': 'result2', 'op': 'union', 'a': 'plate', 'b': 'tool1'},
           {'id': 'tool3',
            'op': 'cylinder',
            'x': '(f2_x)',
            'y': '(f2_y)',
            'z': -1,
            'r': '((thickness)*(1)+(-4))/2',
            'h': 'thickness+2'},
           {'id': 'result4', 'op': 'cut', 'a': 'result2', 'b': 'tool3'},
           {'id': 'tool5',
            'op': 'cylinder',
            'x': '(f3_x)',
            'y': '(f3_y)',
            'z': 'thickness',
            'r': 'f3_diameter/2',
            'h': 'f3_height'},
           {'id': 'result6', 'op': 'union', 'a': 'result4', 'b': 'tool5'},
           {'id': 'tool7',
            'op': 'cylinder',
            'x': '(f1_x)+(f4_x)',
            'y': '(f1_y)+(f4_y)',
            'z': 'thickness+f1_height-((f1_height)*(0.5)+(0))',
            'r': '((((thickness)*(1)+(-4)))*(0.5)+(3))/2',
            'h': 'thickness+f1_height-(thickness+f1_height-((f1_height)*(0.5)+(0)))+1'},
           {'id': 'result8', 'op': 'cut', 'a': 'result6', 'b': 'tool7'}],
 'final': 'result8',
 'frame_features': [{'kind': 'boss',
                     'x_from': 'center',
                     'y_from': 'center',
                     'mirror': 'none',
                     'x': 'f1_x',
                     'y': 'f1_y',
                     'diameter': 'f1_diameter',
                     'height': 'f1_height'},
                    {'kind': 'hole',
                     'x_from': 'center',
                     'y_from': 'center',
                     'mirror': 'none',
                     'x': 'f2_x',
                     'y': 'f2_y',
                     'diameter': 'f2_diameter'},
                    {'kind': 'boss',
                     'x_from': 'center',
                     'y_from': 'center',
                     'mirror': 'none',
                     'x': 'f3_x',
                     'y': 'f3_y',
                     'diameter': 'f3_diameter',
                     'height': 'f3_height'},
                    {'kind': 'boss_pocket',
                     'x_from': 'center',
                     'y_from': 'center',
                     'mirror': 'none',
                     'x': 'f4_x',
                     'y': 'f4_y',
                     'diameter': 'f4_diameter',
                     'recess': 'f4_recess',
                     'parent': 1}],
 'relations': {'f2_diameter': {'source': 'thickness', 'scale': 1, 'offset': -4},
               'f4_recess': {'source': 'f1_height', 'scale': 0.5, 'offset': 0},
               'f4_diameter': {'source': 'f2_diameter', 'scale': 0.5, 'offset': 3}}}

import cadquery as cq

# Edit p and rerun. Lengths use mm and sweep angles use degrees.
p = {'width': 180.0, 'depth': 100.0, 'thickness': 10.0, 'f1_x': -48.0, 'f1_y': 0.0, 'f1_diameter': 36.0, 'f1_height': 12.0, 'f2_x': 0.0, 'f2_y': 25.0, 'f3_x': 48.0, 'f3_y': 0.0, 'f3_diameter': 44.0, 'f3_height': 8.0, 'f4_x': 4.0, 'f4_y': 0.0}

s0 = cq.Solid.makeBox(p['width'], p['depth'], p['thickness'], (((-p['width']) / 2.0), ((-p['depth']) / 2.0), 0.0))
s1 = cq.Solid.makeCylinder((p['f1_diameter'] / 2.0), p['f1_height'], (p['f1_x'], p['f1_y'], p['thickness']))
s2 = s0.fuse(s1)
s3 = cq.Solid.makeCylinder((((p['thickness'] * 1.0) + (-4.0)) / 2.0), (p['thickness'] + 2.0), (p['f2_x'], p['f2_y'], -1.0))
s4 = s2.cut(s3)
s5 = cq.Solid.makeCylinder((p['f3_diameter'] / 2.0), p['f3_height'], (p['f3_x'], p['f3_y'], p['thickness']))
s6 = s4.fuse(s5)
s7 = cq.Solid.makeCylinder((((((p['thickness'] * 1.0) + (-4.0)) * 0.5) + 3.0) / 2.0), (((p['thickness'] + p['f1_height']) - ((p['thickness'] + p['f1_height']) - ((p['f1_height'] * 0.5) + 0.0))) + 1.0), ((p['f1_x'] + p['f4_x']), (p['f1_y'] + p['f4_y']), ((p['thickness'] + p['f1_height']) - ((p['f1_height'] * 0.5) + 0.0))))
s8 = s6.cut(s7)

result = cq.Workplane('XY').newObject([s8])
if 'show_object' in globals():
    show_object(result)
