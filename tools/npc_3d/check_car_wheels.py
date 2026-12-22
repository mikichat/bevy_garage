# 차량 GLB의 바퀴 바깥 면이 차체 벽보다 바깥에 있는지 수치로 검사한다
"""바퀴 노드마다 바퀴 구간(|z - z_바퀴| <= 반지름, 0 <= y <= 2 x 반지름)의 차체 최대 |x|를 구하고,
바퀴 바깥 면 |x| + 폭 / 2 와 비교한다. margin < 0 이면 차체가 바퀴를 덮는다.

사용: python check_car_wheels.py <glb 폴더 또는 파일> [...]
"""
import os
import sys

import numpy as np
import trimesh

# 차종별 바퀴 반지름과 폭 (build_car.py KINDS와 같다)
WHEEL = {
    "sedan": (0.33, 0.22),
    "hatchback": (0.31, 0.20),
    "suv": (0.39, 0.24),
    "van": (0.40, 0.24),
    "bus": (0.50, 0.30),
    "truck": (0.48, 0.30),
}


def check(path):
    kind = os.path.basename(path).replace("car_", "").replace(".glb", "")
    radius, width = WHEEL[kind]
    scene = trimesh.load(path, force="scene")
    body = scene.geometry["car_body_mesh"]
    verts = np.asarray(body.vertices)
    rows = []
    for name in sorted(scene.graph.nodes_geometry):
        if not name.startswith("wheel_"):
            continue
        T, _ = scene.graph[name]
        xw, yw, zw = T[:3, 3]
        outer = abs(xw) + width / 2
        side = verts[np.sign(verts[:, 0]) == np.sign(xw)]
        band = side[(np.abs(side[:, 2] - zw) <= radius) & (side[:, 1] >= 0) & (side[:, 1] <= 2 * radius)]
        if len(band) == 0:
            rows.append((name, outer, None, None))
            continue
        wall = float(np.max(np.abs(band[:, 0])))
        mid = band[np.abs(band[:, 1] - radius) < 0.12]
        wall_mid = float(np.max(np.abs(mid[:, 0]))) if len(mid) else float("nan")
        rows.append((name, outer, wall, wall_mid))
    return kind, rows


def main():
    paths = []
    for arg in sys.argv[1:]:
        if os.path.isdir(arg):
            for k in WHEEL:
                for p in (os.path.join(arg, k, f"car_{k}.glb"), os.path.join(arg, f"car_{k}.glb")):
                    if os.path.exists(p):
                        paths.append(p)
                        break
        else:
            paths.append(arg)
    worst_all = None
    for p in paths:
        kind, rows = check(p)
        worst = None
        for name, outer, wall, wall_mid in rows:
            if wall is None:
                print(f"{kind:9s} {name:10s} 차체 구간 없음")
                continue
            margin = outer - wall
            worst = margin if worst is None else min(worst, margin)
            flag = "OK " if margin >= 0 else "BAD"
            print(f"{kind:9s} {name:10s} 바깥 면 {outer:.3f}  차체 최대 {wall:.3f}  (바퀴 중심 높이 {wall_mid:.3f})  margin {margin:+.3f} {flag}")
        if worst is not None:
            worst_all = worst if worst_all is None else min(worst_all, worst)
    print(f"최소 margin: {worst_all:+.3f} m (0 이상이면 모든 바퀴가 차체보다 바깥)")


if __name__ == "__main__":
    main()
