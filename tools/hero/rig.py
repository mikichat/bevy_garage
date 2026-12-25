# H1 골격: 표준 리그 163뼈를 우리 16 관절로 합치고 DQS·LBS 자세를 계산하는 모듈
"""표준 리그(rigs/standard) 뼈대·가중치를 읽고, 16 관절 골격을 만든다.

- 뼈 순서는 부모가 먼저 오도록 정렬하며, 같은 입력이면 항상 같은 순서가 나온다.
- 자세 계산: 뼈마다 로컬 회전을 주고 전방향 운동학(FK)으로 월드 자세를 구한다.
  bind 메시는 DQS(dual quaternion)로 굽는다. 런타임은 LBS 이므로 확인은 LBS 로 한다.
- 정점마다 관절 가중치는 상위 4개만 남기고 합이 1 이 되게 맞춘다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# 우리 골격 16 관절 (이름, 부모). 팔은 spine 아래, 다리는 pelvis 아래.
JOINTS = [
    "pelvis", "spine", "neck", "head",
    "upper_arm_L", "lower_arm_L", "hand_L",
    "upper_arm_R", "lower_arm_R", "hand_R",
    "upper_leg_L", "lower_leg_L", "foot_L",
    "upper_leg_R", "lower_leg_R", "foot_R",
]
JOINT_PARENT = {
    "spine": "pelvis", "neck": "spine", "head": "neck",
    "upper_arm_L": "spine", "lower_arm_L": "upper_arm_L", "hand_L": "lower_arm_L",
    "upper_arm_R": "spine", "lower_arm_R": "upper_arm_R", "hand_R": "lower_arm_R",
    "upper_leg_L": "pelvis", "lower_leg_L": "upper_leg_L", "foot_L": "lower_leg_L",
    "upper_leg_R": "pelvis", "lower_leg_R": "upper_leg_R", "foot_R": "lower_leg_R",
}
# 관절 위치로 쓰는 표준 뼈 (그 뼈의 머리 위치)
JOINT_SRC_BONE = {
    "pelvis": "root", "spine": "spine03", "neck": "neck01", "head": "head",
    "upper_arm_L": "upperarm01.L", "lower_arm_L": "lowerarm01.L", "hand_L": "wrist.L",
    "upper_arm_R": "upperarm01.R", "lower_arm_R": "lowerarm01.R", "hand_R": "wrist.R",
    "upper_leg_L": "upperleg01.L", "lower_leg_L": "lowerleg01.L", "foot_L": "foot.L",
    "upper_leg_R": "upperleg01.R", "lower_leg_R": "lowerleg01.R", "foot_R": "foot.R",
}
JOINT_INDEX = {j: i for i, j in enumerate(JOINTS)}

_HEAD_BONES = {
    "neck01": "neck", "neck02": "neck", "neck03": "head",
    "head": "head", "jaw": "head", "eye.L": "head", "eye.R": "head",
    "root": "pelvis", "spine01": "pelvis", "pelvis.L": "pelvis", "pelvis.R": "pelvis",
    "spine02": "spine", "spine03": "spine", "spine04": "spine", "spine05": "spine",
    "clavicle.L": "spine", "clavicle.R": "spine", "breast.L": "spine", "breast.R": "spine",
}
_SIDE_PREFIXES = {
    "shoulder01": "upper_arm", "upperarm01": "upper_arm", "upperarm02": "upper_arm",
    "lowerarm01": "lower_arm", "lowerarm02": "lower_arm",
    "wrist": "hand", "metacarpal": "hand", "finger": "hand",
    "upperleg01": "upper_leg", "upperleg02": "upper_leg",
    "lowerleg01": "lower_leg", "lowerleg02": "lower_leg",
    "foot": "foot", "toe": "foot",
}
_SIDE_JOINT = {
    "upper_arm": "upper_arm_{s}", "lower_arm": "lower_arm_{s}", "hand": "hand_{s}",
    "upper_leg": "upper_leg_{s}", "lower_leg": "lower_leg_{s}", "foot": "foot_{s}",
}


def bone_to_joint(name):
    """표준 뼈 이름 -> 우리 관절 이름 (대응이 없으면 None)."""
    if name in _HEAD_BONES:
        return _HEAD_BONES[name]
    # 얼굴 뼈 묶음: 머리 관절에 붙인다.
    for key in ("levator", "temporalis", "oculi", "orbicularis", "oris", "risorius", "special", "tongue"):
        if name.startswith(key):
            return "head"
    if name.endswith((".L", ".R")):
        side = "L" if name.endswith(".L") else "R"
        stem = name[:-2]
        for pre, grp in _SIDE_PREFIXES.items():
            if stem.startswith(pre):
                return _SIDE_JOINT[grp].format(s=side)
    return None


class StdRig:
    """표준 리그 한 벌: 뼈 이름, 부모 인덱스, 머리 위치, 정점별 가중치 (n, B)."""

    def __init__(self, names, parents, heads, W):
        self.names = names
        self.parents = parents
        self.heads = heads
        self.W = W
        self.index = {n: i for i, n in enumerate(names)}


def _bone_head_mesh(bone, base, V, w=None):
    """뼈의 머리 위치를 base 메시 좌표(dm)로 구한다.

    rig.json 의 default_position 은 메시와 다른 좌표계이므로 쓰지 않는다.
    cube_name 그룹(관절 상자)의 정점 평균, 없으면 vertex_indices 평균, 그것도 없으면
    뼈가 움직이는 정점(w 가중치)의 가중 무게중심을 쓴다. 셋 다 없으면 None.
    """
    head = bone["head"]
    cn = head.get("cube_name")
    if cn and cn in base.group_names:
        vi = np.unique(base.fv[base.group_faces(cn)].ravel())
        return V[vi].mean(axis=0)
    if head.get("vertex_indices"):
        return V[np.asarray(head["vertex_indices"], dtype=np.int64)].mean(axis=0)
    if w is not None and w.sum() > 0:
        return (V * w[:, None]).sum(axis=0) / w.sum()
    return None  # 정점과 연결되지 않은 뼈: 호출하는 쪽이 부모 위치를 쓴다


def load_std_rig(rig_path, weights_path, base, V):
    """rig.default.json 과 weights.default.json 을 읽는다. 뼈는 부모가 먼저 오게 정렬한다.

    base 는 geometry.parse_obj 로 읽은 base.obj (관절 상자 그룹), V 는 형상을 적용한 정점 (dm) 이다.
    뼈 머리 위치는 V 로 구하므로 몸 형상을 바꾸면 관절도 따라 움직인다.
    """
    rig = json.loads(Path(rig_path).read_text(encoding="utf-8"))
    wdata = json.loads(Path(weights_path).read_text(encoding="utf-8"))["weights"]

    def depth(n):
        d = 0
        p = rig[n].get("parent")
        while p:
            d += 1
            p = rig[p].get("parent")
        return d

    names = sorted(rig.keys(), key=lambda n: (depth(n), n))
    index = {n: i for i, n in enumerate(names)}
    parents = np.array([index.get(rig[n].get("parent") or "", -1) for n in names], dtype=np.int64)
    nverts = len(V)
    W = np.zeros((nverts, len(names)), dtype=np.float64)
    for bone, pairs in wdata.items():
        if bone not in index:
            continue
        b = index[bone]
        for v, wt in pairs:
            if v < nverts:
                W[v, b] = wt
    heads = np.zeros((len(names), 3))
    for i, n in enumerate(names):  # 부모가 먼저 오므로 부모 위치를 이미 구했다
        h = _bone_head_mesh(rig[n], base, V, W[:, i])
        if h is None:
            h = heads[parents[i]] if parents[i] >= 0 else np.zeros(3)
        heads[i] = h
    return StdRig(names, parents, heads, W)


def qmul(a, b):
    """쿼터니언 곱 (w, x, y, z), 뒤쪽 축 방향 배열 지원."""
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def _qconj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def _mat_to_quat(R):
    """회전 행렬 (..., 3, 3) -> 쿼터니언 (w, x, y, z)."""
    x, y, z, w = np.moveaxis(Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat(), -1, 0)
    q = np.stack([w, x, y, z], axis=-1)
    return q.reshape(R.shape[:-2] + (4,))


def _quat_to_mat(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], axis=-2)


def fk(rig, local):
    """로컬 회전 (B,3,3) 을 받아 월드 회전 R (B,3,3)과 관절 위치 P (B,3)을 구한다.

    기본 자세(local 이 단위 행렬)에서는 P 가 머리 위치 heads 와 같다.
    """
    B = len(rig.names)
    R = np.zeros((B, 3, 3))
    P = np.zeros((B, 3))
    for b in range(B):
        p = rig.parents[b]
        if p < 0:
            R[b] = local[b]
            P[b] = rig.heads[b]
        else:
            R[b] = R[p] @ local[b]
            P[b] = P[p] + R[p] @ (rig.heads[b] - rig.heads[p])
    return R, P


def dqs_pose(V, W, rig, R, P, k=8):
    """정점 V (n,3)를 뼈 자세 (R,P)로 dual quaternion 혼합해 옮긴다. W (n,B) 는 가중치."""
    n, B = W.shape
    kk = min(k, B)
    idx = np.argpartition(-W, kk - 1, axis=1)[:, :kk]
    w = np.take_along_axis(W, idx, axis=1)
    s = w.sum(axis=1, keepdims=True)
    w = np.where(s > 0, w / np.where(s > 0, s, 1.0), 0.0)

    qr_b = _mat_to_quat(R)
    t_b = P - np.einsum("bij,bj->bi", R, rig.heads)
    qt = np.concatenate([np.zeros((B, 1)), t_b], axis=1)
    qd_b = 0.5 * qmul(qt, qr_b)

    QR = qr_b[idx]
    QD = qd_b[idx]
    pivot = np.argmax(w, axis=1)
    ref = QR[np.arange(n), pivot]
    sign = np.sign(np.sum(QR * ref[:, None, :], axis=-1))
    sign[sign == 0] = 1.0
    QR = QR * sign[..., None]
    QD = QD * sign[..., None]
    qr = np.sum(w[..., None] * QR, axis=1)
    qd = np.sum(w[..., None] * QD, axis=1)
    nrm = np.linalg.norm(qr, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    qr = qr / nrm
    qd = qd / nrm
    t = 2.0 * qmul(qd, _qconj(qr))[:, 1:]
    Rm = _quat_to_mat(qr)
    return np.einsum("nij,nj->ni", Rm, V) + t


def lbs_pose(V, W16, locals16, J16):
    """우리 16 관절 골격 LBS. W16 (n,16) 가중치, locals16 (16,3,3) 로컬 회전, J16 (16,3) bind 관절 위치.

    부모 관계는 JOINT_PARENT 를 따른다. 돌려주는 값은 자세가 적용된 정점 위치.
    """
    R = np.zeros((16, 3, 3))
    P = np.zeros((16, 3))
    for j, name in enumerate(JOINTS):
        par = JOINT_PARENT.get(name)
        if par is None:
            R[j] = locals16[j]
            P[j] = J16[j]
        else:
            p = JOINT_INDEX[par]
            R[j] = R[p] @ locals16[j]
            P[j] = P[p] + R[p] @ (J16[j] - J16[p])
    out = np.zeros_like(V)
    for j in range(16):
        m = W16[:, j]
        if not np.any(m):
            continue
        moved = (V - J16[j]) @ R[j].T + P[j]
        out += moved * m[:, None]
    return out


def joint_weights(W_std, rig):
    """표준 뼈 가중치 (n,B) 를 16 관절 (n,16) 으로 합친다. 대응 없는 뼈는 버린다."""
    M = np.zeros((len(rig.names), 16))
    unmapped = []
    for b, name in enumerate(rig.names):
        j = bone_to_joint(name)
        if j is None:
            unmapped.append(name)
            continue
        M[b, JOINT_INDEX[j]] = 1.0
    return W_std @ M, unmapped


def top4(W16):
    """정점마다 가중치 상위 4개만 남기고 합이 1 이 되게 한다 (동점은 번호순)."""
    idx = np.argsort(-W16, axis=1, kind="stable")[:, :4]
    w = np.take_along_axis(W16, idx, axis=1)
    s = w.sum(axis=1, keepdims=True)
    empty = s[:, 0] <= 0
    w = np.where(s > 0, w / np.where(s > 0, s, 1.0), 0.0)
    idx = idx.copy()
    idx[empty] = 0
    w[empty] = 0.0
    w[empty, 0] = 1.0
    return idx, w


def _rot_axis(axis, ang):
    """단위 축 axis 둘레 회전 행렬 (로드리게스)."""
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def bind_locals(rig, arm_out_deg, curl_deg, ankle_x_dm):
    """bind 자세의 로컬 회전 (B,3,3). 팔은 몸 옆으로 내리고, 손바닥은 몸 안쪽(-sgn X)을 본다.

    팔 3단계: (1) 위팔은 어깨→팔꿈치 방향을 몸 바깥 arm_out_deg 로 맞추고, 롤은 rest 팔 평면 법선이 월드 X 에 가깝게 고른다.
    (2) 아래팔은 팔꿈치→손목 방향을 바로 sgn·sin3°, 앞 0.12 로 정한다. (3) 손은 손목 방향을 아래팔에 맞추고,
    손바닥 법선(손목·검지뿌리·새끼뿌리 외적, 좌우 부호 보정)을 몸 안쪽으로 돌린다. 이 롤은 아래팔01·02·손목에 3등분한다.
    curl_deg: 손가락 굽힘. ankle_x_dm: 발목 중심에서 좌우 발목까지 거리 (dm). 다리는 이 거리가 되도록 안쪽으로 모은다.
    """
    B = len(rig.names)
    L = np.tile(np.eye(3), (B, 1, 1))
    idx = rig.index
    H = rig.heads
    X = np.array([1.0, 0.0, 0.0])

    def rot_z(a):
        c, s_ = np.cos(a), np.sin(a)
        return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])

    def unit(v):
        return v / np.linalg.norm(v)

    for side, sgn in (("L", 1.0), ("R", -1.0)):
        u1 = idx[f"upperarm01.{side}"]
        l1 = idx[f"lowerarm01.{side}"]
        l2 = idx[f"lowerarm02.{side}"]
        wr = idx[f"wrist.{side}"]
        mid = idx[f"finger3-1.{side}"]
        ix = idx[f"finger2-1.{side}"]
        pk = idx[f"finger5-1.{side}"]
        a_up = np.deg2rad(arm_out_deg)
        a_fo = np.deg2rad(3.0)
        d_up = unit(np.array([sgn * np.sin(a_up), -np.cos(a_up), -0.03]))
        d_fo = unit(np.array([sgn * np.sin(a_fo), -np.cos(a_fo), 0.12]))

        # (1) 위팔: 어깨→팔꿈치 (rest) 를 d_up 으로 돌리고, 팔 평면 법선이 X 에 가깝도록 d_up 둘레 롤을 고른다
        u_rest = H[l1] - H[u1]
        f_rest = H[wr] - H[l1]
        n_rest = unit(np.cross(u_rest, f_rest))
        R0 = _align(u_rest, d_up)
        best, best_s = 0, -np.inf
        for deg in range(-180, 180):
            s = float((_rot_axis(d_up, np.deg2rad(deg)) @ R0 @ n_rest) @ X)
            if s > best_s + 1e-12:
                best, best_s = deg, s
        Ru = _rot_axis(d_up, np.deg2rad(best)) @ R0
        L[u1] = Ru  # upperarm02 는 단위 회전: 팔꿈치는 d_up 방향으로 고정된다

        # (2) 아래팔: 팔꿈치→손목 방향을 d_fo 로 직접 정한다
        W_fo = _align(f_rest, d_fo)

        # (3) 손: 손목→중지 뿌리 방향을 d_fo 에 맞추고, 손바닥 법선이 몸 안쪽을 보도록 d_fo 둘레로 돌린다
        W_hand = _align(H[mid] - H[wr], d_fo)
        palm0 = np.cross(H[ix] - H[wr], H[pk] - H[wr])
        target = np.array([-sgn, 0.0, 0.0])
        best, best_s = 0, -np.inf
        for deg in range(-180, 180):
            palm = unit(-sgn * (_rot_axis(d_fo, np.deg2rad(deg)) @ W_hand @ palm0))
            s = float(palm @ target)
            if s > best_s + 1e-12:
                best, best_s = deg, s
        psi = np.deg2rad(best)
        W_l1 = _rot_axis(d_fo, psi / 3) @ W_fo
        W_l2 = _rot_axis(d_fo, 2 * psi / 3) @ W_fo
        W_wr = _rot_axis(d_fo, psi) @ W_hand
        L[l1] = Ru.T @ W_l1
        L[l2] = W_l1.T @ W_l2
        L[wr] = W_l2.T @ W_wr

        for name, i in idx.items():
            if not name.startswith("finger") or not name.endswith(f".{side}"):
                continue
            mid_no = name.split("-")[-1][0]
            mult = {"1": 1.0, "2": 1.6, "3": 1.2}.get(mid_no, 1.0)
            L[i] = rot_z(-sgn * np.deg2rad(curl_deg) * mult)

    # 다리 모으기: 좌우 발목 중심 거리를 ankle_x_dm 로 맞춘다 (이분법)
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        ul = idx[f"upperleg01.{side}"]
        foot = idx[f"foot.{side}"]

        def foot_x(phi):
            Lt = L.copy()
            Lt[ul] = rot_z(-sgn * phi)
            R_, P_ = fk(rig, Lt)
            return P_[foot][0]

        lo_p, hi_p = 0.0, 0.6
        target = sgn * ankle_x_dm
        for _ in range(40):
            mid_p = 0.5 * (lo_p + hi_p)
            if sgn * foot_x(mid_p) > sgn * target:
                lo_p = mid_p
            else:
                hi_p = mid_p
        L[ul] = rot_z(-sgn * 0.5 * (lo_p + hi_p))
    return L


def _align(a, b):
    """단위 벡터 a 를 b 로 돌리는 회전 행렬."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = v / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def motion_locals16(kind):
    """점검용 자세 (16,3,3) 로컬 회전. kind: stand, walk, run, jump_arms (수치는 H1 명세)."""
    L = np.tile(np.eye(3), (16, 1, 1))

    def rot_x(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def put(name, a):
        L[JOINT_INDEX[name]] = rot_x(a)

    # H1 명세의 최대 자세만 쓴다 (팔 흔들기는 명세에 없으므로 넣지 않는다)
    if kind == "walk":          # 엉덩이 ±0.45, 무릎 0.9
        put("upper_leg_L", -0.45); put("lower_leg_L", 0.9)
        put("upper_leg_R", 0.45)
    elif kind == "run":         # 엉덩이 ±0.9, 무릎 1.5, 팔꿈치 1.4
        put("upper_leg_L", -0.9); put("lower_leg_L", 1.5)
        put("upper_leg_R", 0.9)
        put("lower_arm_L", -1.4); put("lower_arm_R", -1.4)
    elif kind == "jump_arms":   # 어깨 -2.6 (양팔)
        put("upper_arm_L", -2.6); put("upper_arm_R", -2.6)
    return L
