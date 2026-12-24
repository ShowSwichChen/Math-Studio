"""点云/箭头场的"烘焙旋转"：用正交投影把三维采样画成 2D 帧。

为什么不用 ThreeDScene：ManimCE 的 Cairo 后端对大量 Line3D 做深度排序很慢
（1080p 每段数分钟）。把旋转烘焙成帧后，渲染只是播图，几十秒完成，
视觉上仍是真实三维坐标的投影——代价是相机不能再交互（预告片够用）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import Project


def _project(p: np.ndarray, theta: float, phi: float) -> tuple[np.ndarray, np.ndarray]:
    t, f = np.deg2rad(theta), np.deg2rad(phi)
    # 相机看向原点：屏幕 x 沿绕 z 的切向，屏幕 y 混合 z 与水平分量
    sx = -np.sin(t) * p[:, 0] + np.cos(t) * p[:, 1]
    sy = -np.sin(f) * (np.cos(t) * p[:, 0] + np.sin(t) * p[:, 1]) + np.cos(f) * p[:, 2]
    depth = np.cos(f) * (np.cos(t) * p[:, 0] + np.sin(t) * p[:, 1]) + np.sin(f) * p[:, 2]
    return np.stack([sx, sy], axis=1), depth


def _vortex_lines(data: dict, seeds: int = 14, steps: int = 46, ds: float = 0.09) -> list[np.ndarray]:
    """从 |ω| 的局部高值处出发，沿 ω 方向积分出涡线（真实三维场线）。"""
    from scipy.ndimage import map_coordinates

    ox = np.asarray(data["u"], dtype=np.float32)
    comps = [np.asarray(data[k], dtype=np.float32) for k in ("omega_x", "omega_y", "omega_z")]
    n = comps[0].shape[0]
    mag = np.sqrt(sum(c * c for c in comps))
    thr = np.quantile(mag, 0.995)
    idx = np.argwhere(mag > thr)
    sel = idx[np.linspace(0, len(idx) - 1, min(seeds, len(idx))).astype(int)]
    pts = (sel / n - 0.5) * 2 * np.pi
    lines = []
    for p0 in pts:
        cur = p0.astype(np.float64)
        line = [cur.copy()]
        for _ in range(steps):
            def omega(q):
                g = np.mod(q, 2 * np.pi) / (2 * np.pi) * (n - 1)
                v = [float(np.ravel(map_coordinates(c, [[g[0]], [g[1]], [g[2]]], order=1, mode="grid-wrap"))[0]) for c in comps]
                v = np.array(v)
                nn = np.linalg.norm(v)
                return v / nn if nn > 1e-12 else np.zeros(3)
            k1 = omega(cur)
            k2 = omega(cur + 0.5 * ds * k1)
            k3 = omega(cur + 0.5 * ds * k2)
            k4 = omega(cur + ds * k3)
            cur = cur + ds * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            cur = np.mod(cur + np.pi, 2 * np.pi) - np.pi  # 周期域内回卷，避免画到框外
            line.append(cur.copy())
        lines.append(np.array(line))
    return lines


def render_frames(project: Project, name: str = "tg3d", frames: int = 96, size: int = 720,
                  theta: tuple[float, float] = (-55.0, 15.0), phi: float = 68.0,
                  scale: float = 1.0) -> Path:
    data = np.load(project.data / f"{name}.npz")
    lines = _vortex_lines(dict(data))
    mags = []
    for ln in lines:
        g = np.mod(ln, 2 * np.pi) / (2 * np.pi) * (data["omega_mag"].shape[0] - 1)
        from scipy.ndimage import map_coordinates

        mags.append(map_coordinates(np.asarray(data["omega_mag"], dtype=np.float32),
                                    [g[:, 0], g[:, 1], g[:, 2]], order=1, mode="grid-wrap"))
    vmax = max(float(np.percentile(np.concatenate(mags), 99)), 1e-9)

    from matplotlib import colormaps
    from matplotlib.colors import to_rgb

    half = size / 2.0
    out = np.zeros((frames, size, size, 4), dtype=np.uint8)
    for i in range(frames):
        th = theta[0] + (theta[1] - theta[0]) * i / max(1, frames - 1)
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)
        # 域线框：给观众一个"盒子"的空间线索
        c = np.pi
        corners = np.array([[sx * c, sy * c, sz * c] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
        cxy, _ = _project(corners, th, phi)
        for a, b in edges:
            dr.line([(half + cxy[a, 0] * half / 3.6, half - cxy[a, 1] * half / 3.6),
                     (half + cxy[b, 0] * half / 3.6, half - cxy[b, 1] * half / 3.6)],
                    fill=(139, 147, 161, 46), width=2)
        segs = []
        for li, (ln, mg) in enumerate(zip(lines, mags)):
            xy, depth = _project(ln, th, phi)
            for k in range(len(ln) - 1):
                if np.linalg.norm(ln[k + 1] - ln[k]) > 0.5:
                    continue  # 跨周期的跳变，不连线
                t = min(1.0, float(mg[k]) / vmax)
                r, g, bl = (np.array(to_rgb(colormaps["magma"](0.3 + 0.65 * t))) * 255).astype(int)
                segs.append((float((depth[k] + depth[k + 1]) / 2), xy[k], xy[k + 1], (int(r), int(g), int(bl))))
        zs = [s[0] for s in segs] or [0.0]
        lo, hi = min(zs), max(zs)
        for z, p0, p1, col in sorted(segs, key=lambda s: -s[0]):
            a = 0.35 + 0.65 * (z - lo) / (hi - lo + 1e-9)
            q0 = (half + p0[0] * half / 3.6, half - p0[1] * half / 3.6)
            q1 = (half + p1[0] * half / 3.6, half - p1[1] * half / 3.6)
            dr.line([q0, q1], fill=(col[0], col[1], col[2], int(255 * a)), width=5)
        out[i] = np.array(img)

    dst = project.build / "cloud"
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / f"{name}.npz", frames=out, fps=project.fps)
    return dst / f"{name}.npz"
