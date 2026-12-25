"""겉옷을 원래 자세에서 bind 자세로 옮기는 변형 (조각을 묶은 ARAP) 과 이음매가 벌어지지 않는 Loop 세분."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree


def weld(P, tol=1e-4):
    """같은 자리의 정점을 하나로 묶는다. 돌려주는 값은 (대표 위치, 원래 정점 -> 대표 번호)."""
    _, first, inv = np.unique(np.round(P / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return P[first], inv.reshape(-1)


def bond_edges(P, F, radius, k=6):
    """면의 변에, 이웃하지 않은 조각끼리 radius 안에서 잇는 변을 더한다."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    n = len(P)
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, comp = connected_components(A, directed=False)
    d, j = cKDTree(P).query(P, k=k * 4)
    i = np.repeat(np.arange(n), j.shape[1])
    j, d = j.reshape(-1), d.reshape(-1)
    ok = (d < radius) & (comp[i] != comp[j])
    x = np.unique(np.sort(np.stack([i[ok], j[ok]], 1), axis=1), axis=0)
    return e, x, comp


def arap(P, edges, w, fixed, target, init, iters=60, smooth=0.6):
    """ARAP. fixed 정점은 target 에 두고 나머지는 원래 모양을 지키며 푼다. smooth 는 이웃 회전을 섞는 비율."""
    n = len(P)
    i = np.concatenate([edges[:, 0], edges[:, 1]])
    j = np.concatenate([edges[:, 1], edges[:, 0]])
    ww = np.concatenate([w, w])
    W = sparse.csr_matrix((ww, (i, j)), shape=(n, n))
    L = sparse.diags(np.asarray(W.sum(1)).ravel()) - W
    free = np.nonzero(~fixed)[0]
    fx = np.nonzero(fixed)[0]
    lu = splu(L[free][:, free].tocsc() + 1e-9 * sparse.eye(len(free), format="csc"))
    Lf = L[free][:, fx]
    X = init.copy()
    X[fx] = target[fx]
    Wn = sparse.diags(1.0 / np.maximum(np.asarray(W.sum(1)).ravel(), 1e-12)) @ W
    eij = P[i] - P[j]
    for _ in range(iters):
        S = np.zeros((n, 9))
        np.add.at(S, i, (ww[:, None, None] * eij[:, :, None] * (X[i] - X[j])[:, None, :]).reshape(-1, 9))
        for _ in range(2):
            S = (1 - smooth) * S + smooth * (Wn @ S)
        U, _, Vt = np.linalg.svd(S.reshape(-1, 3, 3))
        R = np.einsum("nji,nkj->nik", Vt, U)
        neg = np.linalg.det(R) < 0
        Vt[neg, 2] *= -1
        R = np.einsum("nji,nkj->nik", Vt, U)
        rhs = np.zeros((n, 3))
        np.add.at(rhs, i, 0.5 * ww[:, None] * np.einsum("nij,nj->ni", R[i] + R[j], eij))
        X[free] = lu.solve(rhs[free] - Lf @ X[fx])
    return X


def subdivide(V, UV, F, FT, W=None):
    """Loop 한 단계 세분. 위치와 가중치는 이음매를 무시한 하나의 면으로, UV 는 조각별로 나눈다."""
    n = len(V)
    m = len(F)

    def edges_of(T, N):
        he = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]).astype(np.int64)
        u, idx, cnt = np.unique(he.min(1) * N + he.max(1), return_inverse=True, return_counts=True)
        return u // N, u % N, idx.reshape(-1), cnt

    a0, a1, eidx, cnt = edges_of(F, n)
    opp = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    X = V if W is None else np.concatenate([V, W], axis=1)
    osum = np.zeros((len(a0), X.shape[1]))
    np.add.at(osum, eidx, X[opp])
    EP = 0.5 * (X[a0] + X[a1])
    it = cnt == 2
    EP[it] = 0.375 * (X[a0[it]] + X[a1[it]]) + 0.125 * osum[it]
    nsum = np.zeros_like(X)
    np.add.at(nsum, a0, X[a1])
    np.add.at(nsum, a1, X[a0])
    val = np.bincount(np.concatenate([a0, a1]), minlength=n).astype(float)
    beta = np.where(val == 3, 3 / 16, 3 / (8 * np.maximum(val, 1)))[:, None]
    NP = (1 - val[:, None] * beta) * X + beta * nsum
    b = cnt != 2
    bs, bc = np.zeros_like(X), np.zeros(n)
    np.add.at(bs, a0[b], X[a1[b]])
    np.add.at(bs, a1[b], X[a0[b]])
    np.add.at(bc, a0[b], 1)
    np.add.at(bc, a1[b], 1)
    two = bc == 2
    NP[two] = 0.75 * X[two] + 0.125 * bs[two]
    NP[(bc > 0) & ~two] = X[(bc > 0) & ~two]
    XP = np.concatenate([NP, EP])

    # UV 를 가진 모서리 정점(코너)별 출력 번호
    K = len(UV)
    cu, cinv = np.unique((F.astype(np.int64) * K + FT).reshape(-1), return_inverse=True)
    T = cinv.reshape(-1, 3)
    C = len(cu)
    t0, t1, tidx, _ = edges_of(T, C)
    src_edge = np.zeros(len(t0), dtype=np.int64)
    src_edge[tidx] = eidx
    Q = UV[cu % K]
    pos = np.concatenate([XP[cu // K], XP[n + src_edge]])
    uv = np.concatenate([Q, 0.5 * (Q[t0] + Q[t1])])
    ab, bc_, ca = C + tidx[:m], C + tidx[m:2 * m], C + tidx[2 * m:]
    F2 = np.concatenate([np.stack([T[:, 0], ab, ca], 1), np.stack([ab, T[:, 1], bc_], 1),
                         np.stack([ca, bc_, T[:, 2]], 1), np.stack([ab, bc_, ca], 1)])
    return pos[:, :3], uv, F2, (None if W is None else pos[:, 3:])


def _align(a, b):
    """a 방향을 b 방향으로 돌리는 가장 작은 회전."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def drape(rest, bind, F, W_full, rig, heads_bind, bond=0.15):
    """겉옷을 팔 내린 자세로 옮긴다. 몸통과 아래팔 끝은 bind 를 따르고 어깨와 팔꿈치는 원래 모양을 지킨다 (단위 dm).

    돌려주는 값은 (새 위치, 조각을 함께 묶은 가중치 섞기 행렬).
    """
    P, inv = weld(rest)
    n = len(P)
    cnt = np.bincount(inv, minlength=n)[:, None]
    T = np.zeros((n, 3))
    np.add.at(T, inv, bind)
    T /= cnt
    Wm = np.zeros((n, W_full.shape[1]))
    np.add.at(Wm, inv, W_full)
    Wm /= cnt
    e, x, _ = bond_edges(P, inv[F], bond)
    E = np.concatenate([e, x])
    arm = np.zeros(n)
    fixed = np.zeros(n, dtype=bool)
    near = np.full(n, np.inf)
    for k, name in enumerate(rig.names):
        if name.split(".")[0].startswith(("upperarm", "lowerarm", "wrist", "finger", "metacarpal")):
            arm += Wm[:, k]
    for s in "LR":
        up, lo, wr = (rig.heads[rig.index[f"{b}.{s}"]] for b in ("upperarm01", "lowerarm01", "wrist"))
        near = np.minimum(near, np.linalg.norm(P - up, axis=1))
        d = (wr - lo) / np.linalg.norm(wr - lo)
        # 소매는 손목 돌림을 따라 비틀지 않고 팔 방향만 따라간다
        up2, lo2, wr2 = (heads_bind[rig.index[f"{b}.{s}"]] for b in ("upperarm01", "lowerarm01", "wrist"))
        Ru = _align(lo - up, lo2 - up2)
        Rf = _align(Ru @ (wr - lo), wr2 - lo2) @ Ru
        side = (arm > 0.9) & (np.sign(P[:, 0]) == np.sign(up[0]))
        along = (P - lo) @ d
        cuff = side & (along > 0.45 * np.linalg.norm(wr - lo))
        T[cuff] = (P[cuff] - lo) @ Rf.T + lo2
        mid = side & (along <= -0.3)
        T[mid] = (P[mid] - lo) @ Ru.T + lo2
        fixed |= cuff
    fixed |= (arm < 0.02) & (near > 1.3)
    X = arap(P, E, np.ones(len(E)), fixed, T, T.copy())
    A = sparse.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    M = 0.5 * sparse.eye(n) + 0.5 * sparse.diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A
    return X[inv], (inv, cnt, M)


def smooth_weights(W, mix, iters):
    """묶인 조각을 따라 가중치를 이웃과 섞는다."""
    inv, cnt, M = mix
    w = np.zeros((len(cnt), W.shape[1]))
    np.add.at(w, inv, W)
    w /= cnt
    for _ in range(iters):
        w = M @ w
    return w[inv] / w[inv].sum(1, keepdims=True)
