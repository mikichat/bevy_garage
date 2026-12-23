import json, struct, sys

def info(path):
    with open(path, 'rb') as f:
        data = f.read()
    magic, ver, length = struct.unpack_from('<4sII', data, 0)
    off = 12
    chunks = []
    while off < len(data):
        clen, ctype = struct.unpack_from('<I4s', data, off)
        chunks.append((ctype, data[off+8:off+8+clen]))
        off += 8 + clen
    j = json.loads(chunks[0][1].decode('utf-8'))
    print('==', path, 'len', len(data), 'chunks', [(c[0], len(c[1])) for c in chunks])
    print(' keys:', sorted(j.keys()))
    print(' asset:', j.get('asset'))
    print(' scenes:', j.get('scenes'), 'scene:', j.get('scene'))
    print(' nodes:', j.get('nodes'))
    print(' meshes:', [(m.get('name'), [ (p.get('mode'), list(p.get('attributes',{}).keys()), 'idx' in p, p.get('material')) for p in m.get('primitives',[])]) for m in j.get('meshes',[])][:3])
    print(' mesh count:', len(j.get('meshes', [])), 'prims total:', sum(len(m.get('primitives',[])) for m in j.get('meshes',[])))
    print(' materials sample:', j.get('materials', [])[:2])
    print(' textures:', j.get('textures'), 'images:', j.get('images'))
    print(' samplers:', j.get('samplers'))
    print(' extensionsUsed:', j.get('extensionsUsed'), 'extensionsRequired:', j.get('extensionsRequired'))
    for i, a in enumerate(j.get('accessors', [])[:6]):
        print('  acc', i, a)
    for i, b in enumerate(j.get('bufferViews', [])[:4]):
        print('  bv', i, b)

info('assets/race_car.glb')
info('assets/race_wheel.glb')
info('assets/car-race.glb')
