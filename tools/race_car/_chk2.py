import json, struct, glob

def load(path):
    data = open(path, 'rb').read()
    clen, ctype = struct.unpack_from('<I4s', data, 12)
    return json.loads(data[20:20+clen].decode('utf-8'))

j = load('assets/race_car.glb')
print('prim0:', {k: (v if k != 'attributes' else v) for k, v in j['meshes'][0]['primitives'][0].items()})
for i, m in enumerate(j['materials']):
    print(i, m)
print('buffers:', j['buffers'])
print('scene0:', j['scenes'], j['nodes'])
npc = glob.glob('assets/npc/*.glb')
print('npc files:', npc[:5])
if npc:
    n = load(npc[0])
    print('npc keys:', sorted(n.keys()))
    print('npc node:', n['nodes'])
    print('npc scene:', n.get('scenes'), 'scene', n.get('scene'))
    print('npc prim0:', n['meshes'][0]['primitives'][0])
    print('npc mat0:', n['materials'][0])
    print('npc extUsed:', n.get('extensionsUsed'))
    print('npc images:', n.get('images'))
