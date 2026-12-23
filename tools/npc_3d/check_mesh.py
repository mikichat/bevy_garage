# GLB 프리미티브의 정점 속성 개수 일치, 인덱스 범위, 뒤집힌 면 (감김 불일치, 법선 역방향)을 검사한다
"""GLB 파일을 검사한다.

사용: python -I check_mesh.py <glb> [<glb> ...]

검사 항목은 프리미티브마다 본다.
  - 속성 개수: POSITION, NORMAL, TEXCOORD_0, COLOR_0의 개수가 모두 같은가, 인덱스가 범위 안인가
  - 감김 불일치: 위치가 같은 정점을 하나로 보고 (용접), 같은 방향 모서리 (a→b)가 두 번 나오면 인접 면이 서로 뒤집혔다
  - 법선 역방향: 면의 기하 법선이 그 면 정점 법선 합과 반대 (내적 < 0)인 면 수
퇴화 면 (같은 정점 두 개 이상)은 뺀다. 문제가 하나라도 있으면 종료 코드 1.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from glb_reader import Glb  # noqa: E402

ATTRS = ("POSITION", "NORMAL", "TEXCOORD_0", "COLOR_0")


def check_prim(g, mesh_name, prim_i, p):
    """프리미티브 하나를 검사한다. 반환: (삼각형 수, 문제 문자열 목록)."""
    problems = []
    attrs = p["attributes"]
    counts = {a: g.gltf["accessors"][attrs[a]]["count"] for a in ATTRS if a in attrs}
    n = counts.get("POSITION", 0)
    bad_attr = {a: c for a, c in counts.items() if c != n}
    if bad_attr:
        problems.append(f"속성 개수 불일치 {counts}")
    pos = np.asarray(g.accessor(attrs["POSITION"]), dtype=np.float64)
    idx = np.asarray(g.accessor(p["indices"]), dtype=np.int64).reshape(-1, 3)
    if len(idx) == 0:
        return 0, problems
    if idx.min() < 0 or idx.max() >= n:
        problems.append(f"인덱스 범위 밖 (정점 {n}개, 최대 {idx.max()})")
        return len(idx), problems
    a, b, c = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    fn = np.cross(b - a, c - a)
    keep = (idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 2] != idx[:, 0]) & (np.linalg.norm(fn, axis=1) > 0)
    idx = idx[keep]
    fn = fn[keep]
    if "NORMAL" in attrs and len(idx):
        nrm = np.asarray(g.accessor(attrs["NORMAL"]), dtype=np.float64)
        opp = int((np.einsum("ij,ij->i", fn, nrm[idx].sum(axis=1)) < 0).sum())
        if opp:
            problems.append(f"법선 역방향 면 {opp}개")
    _, weld = np.unique(np.round(pos, 6), axis=0, return_inverse=True)
    w = np.asarray(weld).reshape(-1)[idx]
    e = np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]])
    key = e[:, 0] * (int(w.max()) + 1) + e[:, 1]
    _, cnt = np.unique(key, return_counts=True)
    dup = int((cnt > 1).sum())
    if dup:
        problems.append(f"감김 불일치 모서리 {dup}개 (같은 방향 모서리가 두 면에 있다)")
    return len(idx), problems


def check_glb(path):
    """GLB 하나를 검사한다. 반환: (총 삼각형 수, [(메시, 프리미티브 번호, 문제)])."""
    g = Glb(path)
    total = 0
    issues = []
    for m in g.gltf["meshes"]:
        for i, p in enumerate(m["primitives"]):
            tris, probs = check_prim(g, m.get("name", "?"), i, p)
            total += tris
            for pr in probs:
                issues.append((m.get("name", "?"), i, pr))
    return total, issues


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    bad = False
    for path in sys.argv[1:]:
        total, issues = check_glb(path)
        print(f"{os.path.basename(path)}: 삼각형 {total}, 문제 {len(issues)}개")
        for mesh, i, pr in issues:
            print(f"  {mesh} 프리미티브 {i}: {pr}")
        bad = bad or bool(issues)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
