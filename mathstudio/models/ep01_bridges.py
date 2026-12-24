"""EP01 柯尼斯堡七桥：图数据 + 路线存在性穷举核验。

图：4 顶点（Kneiphof K / Altstadt A / Vorstadt V / Lomse L）、7 边（a–g）：
K–A×2（a,d）、K–V×2（b,c）、K–L（f）、A–L（e）、V–L（g）；度数 (5,3,3,3)，总度 14。
计算三件事（全部可复现，供 claims ep01-no-euler-walk / ep01-longest-trail-6 /
ep01-connected-needed / ep01-sufficient 引用）：
1) 度数表与握手核对（sum deg == 2|E|）；
2) 从每个起点 DFS 穷举所有不重复边的行走：七桥图无 7 边 trail，最长 trail = 6；
   并验证旁白演示路线 A-e-L-f-K-a-A-d-K-b-V-g-L 是合法的 6 边 trail；
3) Hierholzer 构造在 8 字形（两三角共点，奇度点 0）上产出完整回路；
   断开双环（两个不交三角，全偶度但不连通）穷举确认无全覆盖 trail（最长 3）。
"""
from __future__ import annotations

import numpy as np

from ..dataio import save

# 顶点索引：0=Kneiphof(中心岛) 1=Altstadt(北岸) 2=Vorstadt(南岸) 3=Lomse(东岛)
VERTS = ["Kneiphof", "Altstadt", "Vorstadt", "Lomse"]
# 边：(label, u, v)；a/d=北岸-中心岛，b/c=南岸-中心岛，e=北岸-东岛，f=中心岛-东岛，g=南岸-东岛
EDGES = [("a", 1, 0), ("b", 2, 0), ("c", 2, 0), ("d", 1, 0),
         ("e", 1, 3), ("f", 0, 3), ("g", 2, 3)]
# 地图布局坐标（Manim 世界坐标，x 右 y 上）：北岸上、南岸下、中心岛中左、东岛右
VERTS_XY = np.array([[-1.4, 0.0], [0.0, 1.7], [0.0, -1.7], [2.2, 0.0]], dtype=np.float32)


def _adjacency(edges):
    adj = {v: [] for v in range(4)}
    for ei, (_, u, v) in enumerate(edges):
        adj[u].append((ei, v))
        adj[v].append((ei, u))
    return adj


def _other(edges, ei, v):
    _, u, w = edges[ei]
    return w if u == v else u


def dfs_longest(edges, adj, start):
    """从 start 出发穷举所有不重复边的行走，返回 (最长边数, 是否存在全覆盖 trail)。"""
    n = len(edges)
    best = [0]
    full = [False]
    used = [False] * n

    def rec(v, depth):
        if depth > best[0]:
            best[0] = depth
        if depth == n:
            full[0] = True
            return
        for ei, w in adj[v]:
            if not used[ei]:
                used[ei] = True
                rec(w, depth + 1)
                used[ei] = False

    rec(start, 0)
    return best[0], full[0]


def hierholzer(edges, adj, start):
    """Hierholzer 构造：返回边索引序列（后序反转），图有欧拉道路/回路时覆盖全部边。"""
    used = set()
    out = []

    def walk(v):
        for ei, w in adj[v]:
            if ei not in used:
                used.add(ei)
                walk(w)
                out.append(ei)

    walk(start)
    out.reverse()
    return out


def _circuit_ok(edges, seq, start):
    """校验边序列是合法回路：相邻边共顶点、首尾闭合、无重复边。
    edges 元素可以是 (label,u,v) 或 (u,v)。"""
    if len(set(seq)) != len(seq):
        return False
    v = start
    for ei in seq:
        e = edges[ei]
        u, w = (e[1], e[2]) if len(e) == 3 else (e[0], e[1])
        if u == v:
            v = w
        elif w == v:
            v = u
        else:
            return False
    return v == start


def build(project):
    adj = _adjacency(EDGES)
    deg = np.array([len(adj[v]) for v in range(4)], dtype=np.int32)

    # ---- 1) 握手核对与奇度点计数 ----
    degree_sum = int(deg.sum())
    handshake_ok = degree_sum == 2 * len(EDGES)
    odd_count = int(np.sum(deg % 2 == 1))

    # ---- 2) 七桥图穷举：无欧拉道路，最长 trail = 6 ----
    max_len = 0
    any_full = False
    for s in range(4):
        L, F = dfs_longest(EDGES, adj, s)
        max_len = max(max_len, L)
        any_full = any_full or F
    full_trail_exists = any_full

    # 旁白演示路线：A -e-> L -f-> K -a-> A -d-> K -b-> V -g-> L（6 边，卡在 L）
    demo_labels = ["e", "f", "a", "d", "b", "g"]
    label_to_idx = {lab: i for i, (lab, _, _) in enumerate(EDGES)}
    demo_edges = [label_to_idx[x] for x in demo_labels]
    v = 1  # 从 Altstadt 出发
    demo_ok = True
    for ei in demo_edges:
        _, u, w = EDGES[ei]
        if u == v:
            v = w
        elif w == v:
            v = u
        else:
            demo_ok = False
            break
    demo_ok = demo_ok and len(set(demo_edges)) == len(demo_edges) and len(demo_edges) == 6

    # ---- 3a) Hierholzer 构造验证：8 字形（两三角共点 0，奇度点 0）----
    fig_edges = [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)]
    fig_adj = {i: [] for i in range(5)}
    for ei, (u, w) in enumerate(fig_edges):
        fig_adj[u].append((ei, w))
        fig_adj[w].append((ei, u))
    fig_deg = np.array([len(fig_adj[i]) for i in range(5)])
    fig_odd = int(np.sum(fig_deg % 2 == 1))
    seq = hierholzer(fig_edges, fig_adj, 0)
    hier_ok = len(seq) == len(fig_edges) and _circuit_ok(fig_edges, seq, 0)
    # 回路顶点序列（供场景绘制）
    vseq = [0]
    for ei in seq:
        u, w = fig_edges[ei]
        vseq.append(w if u == vseq[-1] else u)

    # ---- 3b) 断开双环反例：两个不交三角，全偶度但不连通 ----
    dis_edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
    dis_adj = {i: [] for i in range(6)}
    for ei, (u, w) in enumerate(dis_edges):
        dis_adj[u].append((ei, w))
        dis_adj[w].append((ei, u))
    dis_deg = np.array([len(dis_adj[i]) for i in range(6)])
    dis_odd = int(np.sum(dis_deg % 2 == 1))
    dis_max = 0
    dis_full = False
    for s in range(6):
        L, F = dfs_longest(dis_edges, dis_adj, s)
        dis_max = max(dis_max, L)
        dis_full = dis_full or F

    arrays = {
        "edges": np.array([[u, v] for _, u, v in EDGES], dtype=np.int32),
        "edge_ids": np.array([lab for lab, _, _ in EDGES]),
        "degrees": deg,
        "verts_xy": VERTS_XY,
        "fig_circuit": np.array(vseq, dtype=np.int32),  # 8 字形回路顶点序列（闭合）
        "fig_edges": np.array(fig_edges, dtype=np.int32),
    }
    meta = {
        "model_kind": "graph-enumeration",
        "validation_scope": "initial-condition",
        "validation_note": ("七桥图 (状态=(当前顶点,已用边掩码)) 自每个起点 DFS 穷举全部不重复边行走；"
                            "Hierholzer 构造在 8 字形上回读校验；断开双环反例同法穷举。全部结果确定性可复现。"),
        "equation": r"G=(V,E), |V|=4, |E|=7, deg=(5,3,3,3), sumdeg=2|E|=14",
        "assumptions": ["七桥图拓扑按德文维基/英文维基：K–A×2, K–V×2, K–L×1, A–L×1, V–L×1",
                        "trail = 不重复边的行走；欧拉道路 = 覆盖全部边的 trail"],
        "axes": {"verts_xy": "(x,y) 地图布局坐标（北岸上/南岸下/中心岛中左/东岛右）"},
        "checks": {
            "degree_sum": degree_sum,
            "handshake_ok": bool(handshake_ok),
            "odd_vertex_count": odd_count,
            "full_trail_exists": bool(full_trail_exists),
            "max_trail_len": int(max_len),
            "demo_route_valid": bool(demo_ok),
            "demo_route_len": int(len(demo_edges)),
            "fig_odd_count": fig_odd,
            "hierholzer_circuit_ok": bool(hier_ok),
            "hierholzer_edges": int(len(seq)),
            "disconnected_odd_count": dis_odd,
            "disconnected_full_trail": bool(dis_full),
            "disconnected_max_trail": int(dis_max),
        },
        "note": ("七桥图四个奇度顶点 (5,3,3,3) > 2，穷举确认无欧拉道路，最长 trail 6/7；"
                 "8 字形奇度点 0，Hierholzer 产出 6 边完整回路；断开双环全偶度但不连通，"
                 "穷举确认无全覆盖 trail（最长 3/6）——连通性前提不可省。"),
        "inputs": ["storyboard.md", "claims.yaml"],
        "outputs": ["build/data/ep01_bridges.npz"],
    }
    return save(project.data / "ep01_bridges.npz", arrays, meta)
