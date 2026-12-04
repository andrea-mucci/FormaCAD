CAD_GRAPH = {'nodes': [{'id': 'SectionSolid',
            'op': 'sections',
            'kind': 'loft',
            'stock': None,
            'profiles': [{'shape': 'circle', 'offset': 0, 'sizes': ['(base/2)']},
                         {'shape': 'circle', 'offset': 'lower', 'sizes': ['(waist/2)']},
                         {'shape': 'circle', 'offset': 'upper', 'sizes': ['(top/2)']}],
            'ruled': True}],
 'final': 'SectionSolid'}

# Requires this cadbench checkout on the Python import path.
from cadbench.spatial import build as spatial_build

import cadquery as cq

# Edit p and rerun. Lengths use mm and sweep angles use degrees.
p = {'base': 42.0, 'waist': 32.0, 'top': 18.0, 'lower': 14.0, 'upper': 9.0}

s0 = spatial_build(CAD_GRAPH['nodes'][0], p)

result = cq.Workplane('XY').newObject([s0])
if 'show_object' in globals():
    show_object(result)
