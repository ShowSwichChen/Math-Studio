"""体渲染：沿视线取最大值的 MIP（maximum intensity projection）。

为什么是 MIP 而不是 DVR：MIP 是体渲染里最简单、也最容易解释的一种——
“每个像素取这条视线上的最大密度”。它不伪造不透明度累加，也不需要 GPU，
代价是深度信息被压平。片子里必须说清这一点（Q-M 会检查 hedge）。

实现：正交相机、三线性采样（scipy.ndimage.map_coordinates），按行分块省内存。
一帧 360×360、96 个步长的成本在本机约 0.2–0.4 s，预计算成 npz，渲染时只读。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Project


def _rotation(theta_deg: float, phi_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回相机方向 d 与屏幕基 U,V（正交相机）。theta 绕 z，phi 为极角。"""
    t, p = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    d = np.array([np.sin(p) * np.cos(t), np.sin(p) * np.sin(t), np.cos(p)])
    u = np.array([-np.sin(t), np.cos(t), 0.0])
    v = np.cross(d, u)
    return d, u, v


def mip(vol, theta: float = -40.0, phi: float = 60.0, size: int = 360, steps: int = 96,
        vmax: float = 2.0, signed=None) -> "np.ndarray":
    """正交相机下的 MIP（最大强度投影），返回 RGBA（背景 alpha=0）。

    signed 给出同一网格的带符号场（例如 ω_z）：颜色按符号、亮度按 |ω|。
    """
    from scipy.ndimage import map_coordinates

    vol = np.asarray(vol, dtype=np.float32)
    n = vol.shape[0]
    d, u, v = _rotation(theta, phi)
    g = np.linspace(-1.45, 1.45, size, dtype=np.float32)
    depth = np.linspace(-1.45, 1.45, steps, dtype=np.float32)
    scale = (n - 1) / 2.9
    off = (n - 1) / 2.0

    best = np.zeros((size, size), dtype=np.float32)
    kidx = np.zeros((size, size), dtype=np.int32)
    slc = np.zeros((size, size, 3), dtype=np.float32)
    for i in range(size):
        gv = g[i]
        cols = u[None, :] * g[:, None] + v[None, :] * gv  # (size,3)：列方向沿 u
        coords = cols[:, None, :] + d[None, None, :] * depth[None, :, None]  # (size,steps,3)
        grid = coords * scale + off
        vals = map_coordinates(vol, [grid[..., 0], grid[..., 1], grid[..., 2]], order=1, mode="constant")
        k = vals.argmax(axis=1)
        best[i] = vals[np.arange(size), k]
        kidx[i] = k
        slc[i] = cols + d[None, :] * depth[k][:, None]

    out = np.zeros((size, size, 4), dtype=np.uint8)
    mag = np.clip(best / (vmax + 1e-9), 0.0, 1.0)
    alpha = np.clip(1.35 * mag ** 0.85 - 0.10, 0.0, 1.0)
    if signed is None:
        from matplotlib import colormaps
        rgb = colormaps["magma"](np.clip(mag * 0.9 + 0.05, 0, 1))[..., :3] * 255.0
    else:
        signed = np.asarray(signed, dtype=np.float32)
        gg = slc * scale + off
        sv = map_coordinates(signed, [gg[..., 0], gg[..., 1], gg[..., 2]], order=1, mode="constant")
        pos = np.array([255.0, 214.0, 140.0])
        neg = np.array([110.0, 190.0, 255.0])
        t = np.clip(np.abs(sv) / (vmax + 1e-9), 0, 1)[..., None]
        rgb = np.where((sv >= 0)[..., None], pos, neg) * (0.35 + 0.65 * t ** 0.7)
        rgb = rgb + (1.0 - rgb / 255.0) * (t ** 2.4) * 0.55 * 255.0
    out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    out[..., 3] = (alpha * 255).astype(np.uint8)
    return out


def build_series(
    project: Project,
    name: str = "tg3d",
    frames: int = 90,
    size: int = 360,
    steps: int = 96,
    theta: tuple[float, float] = (-50.0, 10.0),
    phi: float = 62.0,
    vmax: float = 2.0,
) -> Path:
    """为一段 Sequence 预计算体渲染帧（相机绕 z 轴转），存 npz。"""
    data = np.load(project.data / f"{name}.npz")
    vol = np.asarray(data["omega_mag"], dtype=np.float32)
    out = project.build / "volume"
    out.mkdir(parents=True, exist_ok=True)
    grid = np.empty((frames, size, size, 4), dtype=np.uint8)
    for i in range(frames):
        th = theta[0] + (theta[1] - theta[0]) * i / max(1, frames - 1)
        signed = np.asarray(data["omega_z"], dtype=np.float32) if "omega_z" in data else None
        grid[i] = mip(vol, theta=th, phi=phi, size=size, steps=steps, vmax=vmax, signed=signed)
    np.savez_compressed(out / f"{name}.npz", frames=grid, fps=project.fps)
    return out / f"{name}.npz"
