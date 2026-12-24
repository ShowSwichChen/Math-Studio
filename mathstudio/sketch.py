"""手绘风格工具箱：把几何图形画成纸上的墨水。

BB-Video 那一路的观感由三件事构成：
1. 线不是尺子画的——每条线带低频抖动，拐角过冲，圆圈画不圆；
2. 颜色是纸上的墨——米白纸、墨黑线、少量马克笔高亮，不用发光色；
3. 一切都"在写"——元素用 Create/Write 一笔一笔出现，不用 FadeIn 弹出。

本模块只提供**画面素材**（与 illustrate.py 的分工一致）：时间轴、旁白、
断言仍归 storyboard / timing / claims 管。所有随机量都由 seed 决定，
同一个 seed 每次渲染得到同一条线——分片缓存与质检才靠得住。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from manim import *  # noqa: F401,F403

INK = "#E8EAED"        # 亮墨（深底上的线色）
PAPER = "#0E1116"      # 深夜蓝底（与 EP01 同底）
PAPER_EDGE = "#1B222C"  # 面填充：比底略亮一档
BRICK = "#E8837A"      # 珊瑚红：反例/奇点
GOLD = "#FFD16B"       # 金：关键新量
TEAL = "#7FD1A8"       # 薄荷绿：结论
BLUE = "#65B7E8"       # 亮蓝：几何

KAI = "Microsoft YaHei"   # 正文标注（与 EP01 同字体）
SHU = "Microsoft YaHei"   # 标题/强调（EP01 只用雅黑）
XING = "Microsoft YaHei"  # 书法强调（EP01 只用雅黑）

DEFAULT_W = 3.2         # 常规线宽（1080p 上约 4 px）


# ---------------------------------------------------------------- 噪声与采样
def wobble(n: int, seed: int = 0, amp: float = 1.0) -> np.ndarray:
    """平滑一维噪声，值域约 [-1, 1]。三个八度叠起来像手抖，不像锯齿。"""
    n = max(2, int(n))
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n)
    out = np.zeros(n)
    for freq, weight in ((1.7, 1.0), (4.3, 0.42), (11.0, 0.16)):
        out += weight * np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))
    out += 0.12 * rng.normal(0, 1, n)
    m = float(np.abs(out).max())
    return amp * out / m if m > 1e-9 else out


def _as_pts(pts) -> np.ndarray:
    a = np.asarray(pts, dtype=float)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.shape[1] == 2:
        a = np.hstack([a, np.zeros((len(a), 1))])
    return a


def resample(pts, step: float = 0.035) -> np.ndarray:
    """按弧长等距重采样，让抖动有均匀的落点。"""
    p = _as_pts(pts)
    if len(p) < 2:
        return p
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    total = float(s[-1])
    if total < 1e-9:
        return p[:1]
    n = max(2, int(round(total / step)) + 1)
    u = np.linspace(0.0, total, n)
    return np.stack([np.interp(u, s, p[:, k]) for k in range(3)], axis=1)


def _normals(p: np.ndarray) -> np.ndarray:
    t = np.gradient(p, axis=0)
    n = np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    t = t / n
    return np.stack([-t[:, 1], t[:, 0], np.zeros(len(t))], axis=1)


# ---------------------------------------------------------------- 笔画
def stroke(pts, amp: float = 0.022, seed: int = 0, color=INK, width: float = DEFAULT_W,
           close: bool = False, step: float = 0.035, smooth: bool = True) -> VMobject:
    """一条手画线：等距重采样 → 沿法向抖 → 平滑。"""
    p = resample(pts, step)
    if close and len(p) > 2:
        p = np.vstack([p, p[:1]])
    if len(p) < 2:
        p = np.vstack([p, p + np.array([0.01, 0.0, 0.0])])
    off = wobble(len(p), seed, amp)
    q = p + _normals(p) * off[:, None]
    m = VMobject(color=color, stroke_width=width)
    if smooth:
        m.set_points_smoothly(q)
    else:
        m.set_points_as_corners(q)
    return m


def hline(p0, p1, **kw) -> VMobject:
    return stroke([_as_pts(p0)[0], _as_pts(p1)[0]], **kw)


def hpoly(pts, closed: bool = False, **kw) -> VMobject:
    p = _as_pts(pts)
    if closed:
        p = np.vstack([p, p[:1]])
    return stroke(p, **kw)


def hcurve(f, t0: float = 0.0, t1: float = 1.0, n: int = 160, **kw) -> VMobject:
    ts = np.linspace(t0, t1, n)
    return stroke(np.array([np.asarray(f(t), dtype=float) for t in ts]), **kw)


def hcircle(center, r: float, **kw) -> VMobject:
    c = _as_pts(center)[0]
    return hcurve(lambda t: c + np.array([r * np.cos(2 * np.pi * t), r * np.sin(2 * np.pi * t), 0.0]),
                  n=max(64, int(40 * r) + 48), **kw)


def hellipse(center, rx: float, ry: float, rot: float = 0.0, **kw) -> VMobject:
    c = _as_pts(center)[0]
    ca, sa = np.cos(rot), np.sin(rot)

    def f(t):
        a, b = 2 * np.pi * t, 0.0
        x, y = rx * np.cos(a), ry * np.sin(a)
        return c + np.array([ca * x - sa * y, sa * x + ca * y, 0.0])

    return hcurve(f, n=max(96, int(50 * max(rx, ry)) + 64), **kw)


def harc(center, r: float, a0: float, a1: float, **kw) -> VMobject:
    c = _as_pts(center)[0]

    def f(t):
        a = a0 + (a1 - a0) * t
        return c + np.array([r * np.cos(a), r * np.sin(a), 0.0])

    return hcurve(f, n=max(32, int(30 * r * abs(a1 - a0)) + 32), **kw)


def harrow(p0, p1, head: float = 0.16, angle: float = 0.42, seed: int = 0,
           color=INK, width: float = DEFAULT_W, shaft: float = 1.0) -> VGroup:
    """手画箭头：杆 + 两笔箭头（不用 Manim 的实心三角）。"""
    a, b = _as_pts(p0)[0], _as_pts(p1)[0]
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return VGroup()
    u = d / L
    tip = a + u * (L * shaft)
    shaft_end = tip - u * head * 0.55
    g = VGroup(stroke([a, shaft_end], seed=seed, color=color, width=width))
    for s in (+1, -1):
        rot = np.array([[np.cos(s * angle), -np.sin(s * angle), 0],
                        [np.sin(s * angle), np.cos(s * angle), 0], [0, 0, 1]])
        back = tip + rot @ (-u) * head
        g.add(stroke([tip, back], seed=seed + 7 * s, color=color, width=width, amp=0.012))
    return g


def handify(mob: VMobject, amp: float = 0.02, seed: int = 0) -> VMobject:
    """给已有的 VMobject 加抖动（保留填充）。用于 MathTex 以外的曲线。"""
    m = mob.copy()
    pts = m.points.copy()
    if len(pts) < 3:
        return m
    off = wobble(len(pts), seed, amp)
    m.points = pts + _normals(pts) * off[:, None]
    return m


# ---------------------------------------------------------------- 文字
def hand_text(s: str, size: float = 34, font: str = KAI, color=INK, **kw) -> Text:
    return Text(s, font=font, font_size=size, color=color, **kw)


def formula(s: str, size: float = 42, color=INK, **kw) -> MathTex:
    return MathTex(s, font_size=size, color=color, **kw)


# ---------------------------------------------------------------- 高亮 / 框 / 划线
def _superellipse_pts(cx: float, cy: float, rx: float, ry: float, power: float = 6.0,
                      n: int = 200) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ct, st = np.cos(t), np.sin(t)
    x = rx * np.sign(ct) * np.abs(ct) ** (2.0 / power)
    y = ry * np.sign(st) * np.abs(st) ** (2.0 / power)
    return np.stack([cx + x, cy + y, np.zeros(n)], axis=1)


def _bbox(target: Mobject) -> tuple[float, float, float, float]:
    """目标的 (x0, y0, x1, y1)：Mobject 与 VGroup 都适用。"""
    left = float(target.get_left()[0])
    right = float(target.get_right()[0])
    bottom = float(target.get_bottom()[1])
    top = float(target.get_top()[1])
    return left, bottom, right, top


def marker(target: Mobject, color=GOLD, alpha: float = 0.16, pad: float = 0.07,
           seed: int = 3) -> VMobject:
    """马克笔背景块：目标后面的一块手涂色。"""
    x0, y0, x1, y1 = _bbox(target)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx = (x1 - x0) / 2 + pad
    ry = (y1 - y0) / 2 + pad * 0.55
    pts = _superellipse_pts(cx, cy, rx, ry, power=5.0)
    pts = pts + _normals(np.vstack([pts, pts[:1]]))[:-1] * wobble(len(pts), seed, 0.03)[:, None]
    m = VMobject(color=color, fill_color=color, fill_opacity=alpha, stroke_width=0)
    m.set_points_smoothly(np.vstack([pts, pts[:1]]))
    m.set_fill(color, alpha)
    return m


def frame_box(target: Mobject, color=INK, pad: float = 0.16, width: float = 2.4,
              seed: int = 5, power: float = 4.0) -> VMobject:
    x0, y0, x1, y1 = _bbox(target)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx = (x1 - x0) / 2 + pad
    ry = (y1 - y0) / 2 + pad
    pts = _superellipse_pts(cx, cy, rx, ry, power=power)
    return stroke(pts, close=True, seed=seed, color=color, width=width, amp=0.016)


def underline(target: Mobject, color=GOLD, y_pad: float = 0.08, seed: int = 11,
              width: float = 3.0, over: float = 0.10) -> VMobject:
    bx0, by0, bx1, _ = _bbox(target)
    x0, x1 = bx0 - over, bx1 + over
    y = by0 - y_pad
    n = 60
    xs = np.linspace(x0, x1, n)
    ys = y + 0.02 * np.sin(np.linspace(0, 3.2 * np.pi, n) + seed)
    return stroke(np.stack([xs, ys, np.zeros(n)], axis=1), seed=seed, color=color,
                  width=width, amp=0.008)


def cross_out(target: Mobject, color=BRICK, width: float = 6.0, seed: int = 21) -> VGroup:
    x0, y0, x1, y1 = _bbox(target)
    g = VGroup()
    for i in range(3):
        j = (i - 1) * 0.06
        g.add(stroke([np.array([x0 - 0.1, y1 + 0.1 + j, 0]), np.array([x1 + 0.1, y0 - 0.1 - j, 0])],
                     seed=seed + i, color=color, width=width, amp=0.012))
    return g


# ---------------------------------------------------------------- 纸
def paper_texture(path: str | Path, w: int = 1920, h: int = 1080, seed: int = 7) -> Path:
    """生成一张米白纸：低频斑块 + 细纤维 + 极轻的暗角。整片幅度 < 12 灰度级。"""
    from PIL import Image

    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base = np.array([14.0, 17.0, 22.0], dtype="float32")
    sw, sh = max(8, w // 16), max(8, h // 16)
    low = rng.normal(0, 1, (sh, sw)).astype("float32")
    low = np.asarray(Image.fromarray(low, mode="F").resize((w, h), Image.BICUBIC), dtype="float32")
    fine = rng.normal(0, 1, (h, w)).astype("float32")
    yy, xx = np.mgrid[0:h, 0:w].astype("float32")
    vig = 1.0 - 0.012 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    img = np.zeros((h, w, 3), dtype="float32")
    for c in range(3):
        img[:, :, c] = base[c] * vig + 2.2 * low + 1.3 * fine
    np.clip(img, 0, 255, out=img)
    Image.fromarray(img.astype("uint8"), mode="RGB").save(path)
    return path


def paper(project, seed: int = 7) -> ImageMobject:
    """整屏纸背景（缓存到 build/assets/paper.png）。"""
    p = paper_texture(Path(project.build) / "assets" / "paper.png", seed=seed)
    tex = ImageMobject(str(p))
    tex.set_height(config.frame_height)
    tex.set_width(config.frame_width)
    tex.move_to(ORIGIN)
    tex.set_z_index(-50)
    return tex


# ---------------------------------------------------------------- 带状曲面
def ribbon(center, half_width, t0: float = 0.0, t1: float = 1.0, n: int = 181,
           fill=PAPER_EDGE, border=INK, seed: int = 0, amp: float = 0.014,
           rules: int = 0, rule_color=None, rule_width: float = 1.6,
           width: float = DEFAULT_W) -> dict:
    """一条**带子**：中心线 + 两侧边，半宽的正负翻转就是扭转。

    center(t) → 点；half_width(t) → 标量（可以为负，负号就是翻到背面）。
    返回 {"fill", "edge1", "edge2", "center", "rules"}，全部带手绘抖动，
    调用方用 always_redraw / updater 改变 t 参数即可做出"扭起来"的动画。
    """
    ts = np.linspace(t0, t1, n)
    pts = np.array([np.asarray(center(t), dtype=float) for t in ts])
    nrm = _normals(pts)
    w = np.array([float(half_width(t)) for t in ts])
    e1 = pts + nrm * w[:, None]
    e2 = pts - nrm * w[:, None]
    # 抖动逐条独立，但共用一个 seed 前缀，保证同一 t 下两条边一起动
    e1 = e1 + nrm * wobble(n, seed + 1, amp)[:, None]
    e2 = e2 + nrm * wobble(n, seed + 2, amp)[:, None]

    poly = np.vstack([e1, e2[::-1], e1[:1]])
    fill_m = VMobject(stroke_width=0, fill_color=fill, fill_opacity=1.0)
    fill_m.set_points_smoothly(poly)
    fill_m.set_fill(fill, 1.0)

    out = {
        "fill": fill_m,
        "edge1": stroke(e1, seed=seed + 3, color=border, width=width, amp=amp),
        "edge2": stroke(e2, seed=seed + 4, color=border, width=width, amp=amp),
        "center": stroke(pts, seed=seed + 5, color=border, width=0.8, amp=amp * 0.5),
        "pts": pts,
        "e1": e1,
        "e2": e2,
    }
    if rules:
        idx = np.linspace(0, n - 1, rules + 2)[1:-1].astype(int)
        rc = rule_color or border
        out["rules"] = VGroup(*[
            stroke([e1[i], e2[i]], seed=seed + 40 + k, color=rc, width=rule_width, amp=amp * 0.6)
            for k, i in enumerate(idx)
        ])
    return out


def band_point(pts: np.ndarray, e1: np.ndarray, e2: np.ndarray, s: float):
    """带子上参数 s∈[0,1] 处的中心点与两条边点（供箭头/笔迹贴着带子走）。"""
    n = len(pts) - 1
    x = min(max(s, 0.0), 1.0) * n
    i = min(n - 1, int(x))
    f = x - i
    c = pts[i] * (1 - f) + pts[i + 1] * f
    a = e1[i] * (1 - f) + e1[i + 1] * f
    b = e2[i] * (1 - f) + e2[i + 1] * f
    return c, a, b


# ---------------------------------------------------------------- 小工具
def dot(p, r: float = 0.055, color=INK, opacity: float = 1.0) -> Dot:
    return Dot(_as_pts(p)[0], radius=r, color=color, fill_opacity=opacity)


def caption(text: str, project, size: float = 26, color=INK, **kw) -> Text:
    """纸面注释（默认楷体），不参与字幕安全区。"""
    return Text(text, font=project.cfg.get("hand_font", KAI), font_size=size, color=color, **kw)


def note(scene, text: str, at, size: float = 26, color=INK, **kw) -> Text:
    """在场景里直接贴一条手写注释。"""
    t = Text(text, font=scene.project.cfg.get("hand_font", KAI), font_size=size, color=color, **kw)
    t.move_to(at)
    scene.add(t)
    return t

# --------------------------------------------------------------------------
# 方向标记：⊙ 正面朝上 / ⊗ 正面朝下（可定向性演示用同一套图标）
# --------------------------------------------------------------------------
def odot(center, r: float = 0.16, color: str = INK, width: float = 2.8, seed: int = 0) -> VGroup:
    """⊙：法向朝观者（"正面朝上"）。手画圆 + 中心实心点。"""
    c = np.array([center[0], center[1], 0.0])
    return VGroup(hcircle(c, r, color=color, width=width, seed=seed),
                  Dot(c, radius=r * 0.34, color=color))


def otimes(center, r: float = 0.16, color: str = BRICK, width: float = 2.8,
           seed: int = 0) -> VGroup:
    """⊗：法向背对观者（"正面朝下"）。手画圆 + 两条交叉笔画。"""
    c = np.array([center[0], center[1], 0.0])
    k = 0.64 * r
    return VGroup(hcircle(c, r, color=color, width=width, seed=seed),
                  hline(c + np.array([-k, -k, 0]), c + np.array([k, k, 0]),
                        color=color, width=width, seed=seed + 1),
                  hline(c + np.array([k, -k, 0]), c + np.array([-k, k, 0]),
                        color=color, width=width, seed=seed + 2))


# --------------------------------------------------------------------------
# 预渲染三维英雄图（tools/hero.py 的产物）：PNG + 投影曲线 JSON
# --------------------------------------------------------------------------
def hero(name: str, project, width: float = 7.6, center=(0.0, 0.0)):
    """把 assets/<name>.png 贴到画面，并给出像素→世界坐标的换算。

    返回 (img, meta, to_world, curve)。curve(key, t0, t1) 取 JSON 里那条投影曲线
    的一段（key 为 center / edge / seam），已经换算成世界坐标，可以直接画箭头、
    笔迹或者让一个点沿它跑。
    """
    root = Path(project.dir) / "assets"
    img = ImageMobject(str(root / f"{name}.png"))
    img.set_width(width)
    img.move_to([center[0], center[1], 0.0])
    meta_file = root / f"{name}.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    else:   # 只出了图、没导投影曲线：仍然能贴图，只是画不了沿线的东西
        with PILImage.open(root / f"{name}.png") as _im:
            meta = {"size": list(_im.size), "curves": {}}

    def to_world(px, py):
        w, h = meta["size"]
        return np.array([img.get_left()[0] + px / w * img.width,
                         img.get_top()[1] - py / h * img.height, 0.0])

    def curve(key: str, t0: float = 0.0, t1: float = 1.0) -> np.ndarray:
        pts = np.array(meta["curves"][key], dtype=float)
        i0 = int(round(t0 * (len(pts) - 1)))
        i1 = int(round(t1 * (len(pts) - 1)))
        return np.array([to_world(x, y) for x, y in pts[i0:i1 + 1]])

    return img, meta, to_world, curve

# --------------------------------------------------------------------------
# 两种最常用的"纸带"摆法：直的和环的（ribbon 的薄包装）
# --------------------------------------------------------------------------
def band_strip(p0, p1, half_w: float = 0.36, **kw):
    """直纸条：从 p0 到 p1，中心线 + 固定半宽。"""
    a = np.array([p0[0], p0[1], 0.0])
    b = np.array([p1[0], p1[1], 0.0])
    return ribbon(lambda t: a + (b - a) * t, lambda t: half_w, **kw)


def band_ring(center=(0.0, 0.0), rx: float = 3.0, ry: float = 1.3, half_w: float = 0.36,
              phase: float = 0.0, **kw):
    """环带：椭圆中心线，半宽固定。要求 half_w < ry*ry/rx，否则内圈会尖点自交。"""
    cx, cy = center

    def c(t):
        a = 2 * np.pi * t + phase
        return np.array([cx + rx * np.cos(a), cy + ry * np.sin(a), 0.0])

    return ribbon(c, lambda t: half_w, **kw)


def group(r, keys=("fill", "edge1", "edge2", "rules")) -> VGroup:
    """把 ribbon() 的返回值收成一个 VGroup（方便整体淡出）。"""
    return VGroup(*[r[k] for k in keys if k in r])


def on_curve(pts, f: float):
    """按参数 f∈[0,1] 在折线 pts 上取点（等弧长近似：直接按索引插值）。"""
    k = np.clip(f, 0.0, 1.0) * (len(pts) - 1)
    i = int(np.floor(k))
    j = min(i + 1, len(pts) - 1)
    return np.array(pts[i]) * (1 - (k - i)) + np.array(pts[j]) * (k - i)
