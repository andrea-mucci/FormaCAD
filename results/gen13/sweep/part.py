CAD_GRAPH = {'nodes': [{'id': 'Sweep',
            'op': 'sweeps',
            'spine': {'spline': True,
                      'points': [['0', '0'], ['bend / 5', 'height / 2'], ['bend', 'height']]},
            'plane': 'XY',
            'profiles': [{'kind': 'circle',
                          'offset': '0',
                          'center': ['0', '0'],
                          'dims': ['diameter / 2']}],
            'frenet': False}],
 'final': 'Sweep'}

# Requires this cadbench checkout on the Python import path.
from cadbench.spatial import build as spatial_build

import cadquery as cq

# Edit p and rerun. Lengths use mm and sweep angles use degrees.
p = {'diameter': 4.0, 'height': 30.0, 'bend': 5.0}

s0 = spatial_build(CAD_GRAPH['nodes'][0], p)

result = cq.Workplane('XY').newObject([s0])
if 'show_object' in globals():
    show_object(result)
