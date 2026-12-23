import sys, numpy as np
sys.path.insert(0, 'tools/race_car')
import check_race_car as C
import build_race_car as B
cb = B.build_car(); wb = B.build_wheel()
body = C.builder_tris(cb); wt = C.wheel_tris(wb)
w = C.place(wt, C.WHEEL_X, C.WHEEL_Y, C.WHEEL_Z, -1.0, -45.0)
wmin, wmax = C.bbox(w)
near = np.all(body.max(1) >= wmin - 0.002, axis=1) & np.all(body.min(1) <= wmax + 0.002, axis=1)
cand = body[near]
pbmin = w.min(1); pbmax = w.max(1)
count=0
for i in range(len(cand)):
    cmin = cand[i].min(0); cmax = cand[i].max(0)
    ov = np.all(pbmax >= cmin, axis=1) & np.all(pbmin <= cmax, axis=1)
    wi = np.nonzero(ov)[0]
    if len(wi) == 0: continue
    hit = C.tri_tri_intersect(np.repeat(cand[i:i+1], len(wi), axis=0), w[wi])
    if hit.any():
        count+=1
        if count<8:
            wh = w[wi[hit]]
            print('body tri cen', np.round(cand[i].mean(0),3), 'n wheel hits', int(hit.sum()), 'wheel cen', np.round(wh.mean(1),3).tolist()[:2])
print('total', count)
