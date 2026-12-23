p='tools/race_car/build_race_car.py'
s=open(p,encoding='utf-8').read()
block=open('tools/race_car/_car_block.txt',encoding='utf-8').read()
marker='# ---------------------------------------------------------------------------\n# main\n'
assert marker in s
s=s.replace(marker, block + marker, 1)
old='''    if only in ("all", "car"):
        pass
'''
new='''    if only in ("all", "car"):
        cb = build_car()
        path = os.path.join(ASSETS, "race_car.glb")
        nbytes = write_glb(path, cb, car_materials(), "race_car_mesh", "race_car")
        print(f"wrote {path}: {nbytes} bytes, {cb.tri_count()} tris, {cb.vert_count()} verts")
'''
assert old in s
s=s.replace(old,new,1)
open(p,'w',encoding='utf-8').write(s)
print('spliced')
