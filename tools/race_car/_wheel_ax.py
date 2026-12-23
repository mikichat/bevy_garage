import sys
import numpy as np
sys.path.insert(0, 'tools/npc_3d')
from glb_reader import Glb

def report(path):
    g = Glb(path)
    print('==', path, 'nodes:', g.gltf.get('nodes'))
    for mi, m in enumerate(g.gltf['meshes']):
        for pi, p in enumerate(m['primitives']):
            P = g.accessor(p['attributes']['POSITION']).astype(np.float64)
            mat = g.gltf['materials'][p.get('material', 0)].get('name') if 'materials' in g.gltf else '?'
            rxy = np.hypot(P[:,0], P[:,1])
            rxz = np.hypot(P[:,0], P[:,2])
            ryz = np.hypot(P[:,1], P[:,2])
            print(f' mesh{mi} prim{pi} mat={mat} n={len(P)} bbox min={P.min(0).round(3)} max={P.max(0).round(3)}')
            print(f'   rxy mean={rxy.mean():.3f} max={rxy.max():.3f} | rxz mean={rxz.mean():.3f} max={rxz.max():.3f} | ryz mean={ryz.mean():.3f} max={ryz.max():.3f}')
            # spread of each axis
            print(f'   std x={P[:,0].std():.3f} y={P[:,1].std():.3f} z={P[:,2].std():.3f}')

report('assets/wheelRacing.glb')
report('assets/race_wheel.glb')
