"""曲面的可计算模型：多边形粘贴模型 + 三角网格。

只做组合与计数，不做渲染（画面归 sketch.py / scenes/*.py，断言归 claims.yaml）。
两件事必须在代码里算过、而不是"记得是这样"：

1. 多边形商曲面的 V / E / F / χ / 可定向性；
2. 顶点链环（link）是不是一个圆——这是"粘出来的是不是流形"的判据。

三角网格一侧用来核 spherer/torus 的 χ，以及"每条边恰好属于两个面"。
"""
from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------- 并查集
class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra

    def classes(self):
        out = {}
        for x in list(self.p):
            out.setdefault(self.find(x), []).append(x)
        return out


# ---------------------------------------------------------------- 多边形商
@dataclass
class PolygonSurface:
    """n 边形，四边（或 n 边）两两相粘。

    ident: [(i, j, rev), ...]，第 i 边与第 j 边是同一个边类。
      rev=False → i 的起点贴 j 的起点（"顺着粘"）
      rev=True  → i 的起点贴 j 的终点（"反着粘"）
    第 k 条边从角 k 走到角 (k+1) % n（逆时针）。
    """
    n: int
    ident: list

    def __post_init__(self):
        used = sorted({s for pair in self.ident for s in pair[:2]})
        if used != list(range(self.n)):
            raise ValueError(f"粘合表必须覆盖每一条边：用到 {used}，应为 {list(range(self.n))}")
        self._build()

    # -- 构造 ---------------------------------------------------------
    def _build(self):
        n = self.n
        # 边类：同一条边可以出现在多个配对里（信封式全粘）
        euf = _UF()
        for i in range(n):
            euf.find(i)
        for i, j, _rev in self.ident:
            euf.union(i, j)
        self.edge_of = {k: euf.find(k) for k in range(n)}
        self.e = len(set(self.edge_of.values()))

        # 角 → 顶点类（按边的 rev 关系并起来）
        uf = _UF()
        for i in range(n):
            uf.find(("v", i))
        for i, j, rev in self.ident:
            a, b = (i + 1) % n, (j + 1) % n          # 各边的终点角
            if rev:
                uf.union(("v", a), ("v", j))          # i 的终点 ↔ j 的起点
                uf.union(("v", i), ("v", b))          # i 的起点 ↔ j 的终点
            else:
                uf.union(("v", i), ("v", j))
                uf.union(("v", a), ("v", b))
        cls = uf.classes()
        self.vertex_of = {}
        self.vertices = []
        for root, members in cls.items():
            k = len(self.vertices)
            self.vertices.append([m[1] for m in members])
            for c in members:
                self.vertex_of[c[1]] = k

        self.v = len(self.vertices)
        self.f = 1

        # 可定向性：唯一的面诱导每条边的方向；成对的边必须被诱导出**相反**的方向。
        self.orientable = True
        for i, j, rev in self.ident:
            # 边界逆时针走：第 i 边被诱导的方向是 角 i → 角 i+1。
            # 若 i 的起点贴 j 的起点（"顺着粘"），两者被诱导的方向相同 → 不可定向。
            # 一条边与自身相粘（i==j，单边形的射影平面）时两"份"边界同向 → 也不可定向。
            if (not rev) or i == j:
                self.orientable = False

        # 顶点链环：节点 = 半边（边类，端），边 = 角（相邻两条边）
        self.link_ok = {}
        for vid in range(self.v):
            inc = _UF()          # 半边并查集（由边类的 rev 决定）
            for i, j, rev in self.ident:
                if rev:
                    inc.union(("h", i, 0), ("h", j, 1))
                    inc.union(("h", i, 1), ("h", j, 0))
                else:
                    inc.union(("h", i, 0), ("h", j, 0))
                    inc.union(("h", i, 1), ("h", j, 1))
            corners = [k for k in range(n) if self.vertex_of[k] == vid]
            edges = []
            for k in corners:
                a = ("h", (k - 1) % n, 1)      # 上一条边在该角的终点端
                b = ("h", k, 0)                # 这一条边在该角的起点端
                edges.append((inc.find(a), inc.find(b)))
            nodes = {x for e in edges for x in e}
            deg = {x: 0 for x in nodes}
            for a, b in edges:
                deg[a] += 1
                deg[b] += 1
            # 连通性
            adj = {x: set() for x in nodes}
            for a, b in edges:
                adj[a].add(b)
                adj[b].add(a)
            seen, stack = set(), [next(iter(nodes))] if nodes else []
            while stack:
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x)
                stack.extend(adj[x] - seen)
            self.link_ok[vid] = bool(nodes) and all(d == 2 for d in deg.values()) and len(seen) == len(nodes)

    # -- 结论 ---------------------------------------------------------
    @property
    def chi(self) -> int:
        return self.v - self.e + self.f

    @property
    def manifold(self) -> bool:
        return all(self.link_ok.values())

    @property
    def name(self) -> str:
        if not self.manifold:
            return "非流形"
        if self.orientable:
            g = (2 - self.chi) // 2
            return "球面" if g == 0 else f"亏格 {g} 可定向曲面"
        k = 2 - self.chi
        return {1: "射影平面", 2: "克莱因瓶"}.get(k, f"不可定向曲面（{k} 个交叉帽）")

    def table(self) -> dict:
        return {
            "n_gon": self.n,
            "vertices": self.v,
            "edges": self.e,
            "faces": self.f,
            "chi": self.chi,
            "orientable": self.orientable,
            "manifold": self.manifold,
            "link_degrees": {str(k): v for k, v in self.link_ok.items()},
            "surface": self.name,
        }


# ---------------------------------------------------------------- 三角网格
@dataclass
class TriMesh:
    """三角网格。faces 里每个三角形三个顶点下标，逆时针。"""
    verts: list
    faces: list

    def __post_init__(self):
        self._edge_use = {}
        for a, b, c in self.faces:
            for u, v in ((a, b), (b, c), (c, a)):
                key = (min(u, v), max(u, v))
                self._edge_use[key] = self._edge_use.get(key, 0) + 1

    @property
    def v(self):
        return len(self.verts)

    @property
    def e(self):
        return len(self._edge_use)

    @property
    def f(self):
        return len(self.faces)

    @property
    def chi(self):
        return self.v - self.e + self.f

    @property
    def closed(self):
        return all(c == 2 for c in self._edge_use.values())

    def orientable(self) -> bool:
        """对偶传播：沿公共边把两个面的方向对齐，冲突即不可定向。"""
        edge_faces = {}
        for fi, (a, b, c) in enumerate(self.faces):
            for u, v in ((a, b), (b, c), (c, a)):
                edge_faces.setdefault((min(u, v), max(u, v)), []).append((fi, u, v))
        flip = [None] * self.f
        for start in range(self.f):
            if flip[start] is not None:
                continue
            flip[start] = False
            stack = [start]
            while stack:
                fi = stack.pop()
                a, b, c = self.faces[fi]
                for u, v in ((a, b), (b, c), (c, a)):
                    for fj, x, y in edge_faces[(min(u, v), max(u, v))]:
                        if fj == fi:
                            continue
                        # 逆时针下同一条边应当反向出现
                        want = flip[fi] if (u, v) != (x, y) else (not flip[fi])
                        if flip[fj] is None:
                            flip[fj] = want
                            stack.append(fj)
                        elif flip[fj] != want:
                            return False
        return True


def tetrahedron() -> TriMesh:
    """四面体的表面：4 顶点 6 边 4 面。"""
    v = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.9, 0.0), (0.5, 0.3, 1.0)]
    f = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
    return TriMesh(v, f)


def torus_grid(n: int = 3) -> TriMesh:
    """环面的周期三角网格：n×n 个顶点，(i,j) 的邻居 (i±1,j), (i,j±1)。"""
    vid = lambda i, j: (i % n) * n + (j % n)
    verts = [(float(i), float(j), 0.0) for i in range(n) for j in range(n)]
    faces = []
    for i in range(n):
        for j in range(n):
            a, b = vid(i, j), vid(i + 1, j)
            c, d = vid(i + 1, j + 1), vid(i, j + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))
    return TriMesh(verts, faces)


# ---------------------------------------------------------------- 标准模型
def models() -> dict:
    """全片用到的模型（第四项是给画面用的名字）。"""
    return {
        # 正方形：下 0、右 1、上 2、左 3（逆时针）
        "torus_square":  PolygonSurface(4, [(0, 2, True), (1, 3, True)]),
        "klein_square":  PolygonSurface(4, [(0, 2, False), (1, 3, True)]),
        "rp2_square":    PolygonSurface(4, [(0, 2, False), (1, 3, False)]),
        "envelope":      PolygonSurface(4, [(0, 1, False), (1, 2, False), (2, 3, False)]),
        "rp2_monogon":   PolygonSurface(1, [(0, 0, True)]),   # 圆盘，边界按 z↦z̄ 粘
        # 八边形词 a b a⁻¹ b⁻¹ c d c⁻¹ d⁻¹：s0~s2, s1~s3, s4~s6, s5~s7
        "genus2_octagon": PolygonSurface(8, [(0, 2, True), (1, 3, True), (4, 6, True), (5, 7, True)]),
    }


def check() -> list:
    """返回每个模型的表；任何一条预期不符就抛 AssertionError。"""
    m = models()
    expect = {
        "torus_square":  dict(v=1, e=2, f=1, chi=0,  ori=True,  manifold=True,  name="亏格 1 可定向曲面"),
        "klein_square":  dict(v=1, e=2, f=1, chi=0,  ori=False, manifold=True,  name="克莱因瓶"),
        "rp2_square":    dict(v=2, e=2, f=1, chi=1,  ori=False, manifold=True,  name="射影平面"),
        "envelope":      dict(v=1, e=1, f=1, chi=1,  ori=False, manifold=False, name="非流形"),
        "rp2_monogon":   dict(v=1, e=1, f=1, chi=1,  ori=False, manifold=True,  name="射影平面"),
        "genus2_octagon": dict(v=1, e=4, f=1, chi=-2, ori=True, manifold=True,  name="亏格 2 可定向曲面"),
    }
    out = []
    for key, surf in m.items():
        t = surf.table()
        want = expect[key]
        for k, w in want.items():
            got = t[{"v": "vertices", "e": "edges", "f": "faces", "ori": "orientable", "name": "surface"}.get(k, k)]
            assert got == w, f"{key}.{k}: {got!r} != {w!r}"
        out.append({"model": key, **t})
    t4, tg = tetrahedron(), torus_grid(3)
    assert (t4.v, t4.e, t4.f) == (4, 6, 4) and t4.chi == 2 and t4.closed and t4.orientable()
    assert (tg.v, tg.e, tg.f) == (9, 27, 18) and tg.chi == 0 and tg.closed and tg.orientable()
    out.append({"model": "sphere_tetra", "vertices": t4.v, "edges": t4.e, "faces": t4.f,
                "chi": t4.chi, "closed": t4.closed, "orientable": t4.orientable()})
    out.append({"model": "torus_3x3", "vertices": tg.v, "edges": tg.e, "faces": tg.f,
                "chi": tg.chi, "closed": tg.closed, "orientable": tg.orientable()})
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(check(), ensure_ascii=False, indent=2))
