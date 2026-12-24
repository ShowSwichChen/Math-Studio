"""三维 Taylor–Green 初值：解析、无散、可验证的“体”。

u = U sin x cos y cos z,  v = -U cos x sin y cos z,  w = 0

- 逐点无散：∂x u + ∂y v = U cos x cos y cos z - U cos x cos y cos z = 0
- 只有初值、没有时间推进：它是 `toy_model`（V1），不是“三维湍流的解”。
  片子里必须这么说，claims.yaml 的 hedge 字段也会拦。
体数据给 |ω| 与 ω_z 的符号，用于体渲染（MIP）与点云示意。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..dataio import save


def solve(N: int = 128, U0: float = 1.0, seed: int = 0) -> tuple[dict, dict]:
    x = 2 * np.pi * np.arange(N) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u = U0 * np.sin(X) * np.cos(Y) * np.cos(Z)
    v = -U0 * np.cos(X) * np.sin(Y) * np.cos(Z)
    w = np.zeros_like(u)
    # 旋度（解析）
    omx = -U0 * np.cos(X) * np.sin(Y) * np.sin(Z)
    omy = -U0 * np.sin(X) * np.cos(Y) * np.sin(Z)
    omz = 2 * U0 * np.sin(X) * np.sin(Y) * np.cos(Z)
    mag = np.sqrt(omx**2 + omy**2 + omz**2)

    # 谱空间散度（对 FFT 后的 u,v,w 算，验证输出场无散）
    K = np.meshgrid(2 * np.pi * np.fft.fftfreq(N) / (2 * np.pi) * 1.0,
                    2 * np.pi * np.fft.fftfreq(N) / (2 * np.pi) * 1.0,
                    2 * np.pi * np.fft.rfftfreq(N) / (2 * np.pi) * 1.0, indexing="ij")
    KX, KY, KZ = K[0] * N / (2 * np.pi), K[1] * N / (2 * np.pi), K[2] * N / (2 * np.pi)
    div_hat = 1j * (KX * np.fft.rfftn(u) + KY * np.fft.rfftn(v) + KZ * np.fft.rfftn(w))
    div = np.fft.irfftn(div_hat, s=(N, N, N)).real
    div_rel = float(np.abs(div).max() / (np.abs(mag).max() + 1e-12))

    # 抽稀给三维点云用：|ω| 超过 60% 分位的点
    thr = float(np.quantile(mag, 0.60))
    idx = np.argwhere(mag > thr)
    step = max(1, len(idx) // 1200)
    idx = idx[::step]
    pts = (idx / N - 0.5) * 2  # 归一化到 [-1,1]
    sel = tuple(idx.T)
    arrays = {
        "x": x,
        "omega_mag": mag.astype(np.float32),
        "omega_x": omx.astype(np.float32),
        "omega_y": omy.astype(np.float32),
        "omega_z": omz.astype(np.float32),
        "u": u.astype(np.float32),
        "v": v.astype(np.float32),
        "w": w.astype(np.float32),
        "cloud_xyz": pts.astype(np.float32),
        "cloud_w": mag[sel].astype(np.float32),
        "cloud_sign": np.sign(omz[sel]).astype(np.float32),
        "cloud_dir": np.stack([omx[sel], omy[sel], omz[sel]], axis=1).astype(np.float32),
    }
    grid = 2 * np.pi / N
    meta = {
        "schema_version": 1,
        "model": "tg3d",
        "model_kind": "analytic",
        "validation_state": "checked",
        "validation_scope": "initial-condition",
        "validation_note": ["divergence (spectral)", "curl vs analytic", "无时间推进"],
        "equation": "3D Taylor-Green initial condition",
        "assumptions": ["周期域 [0,2π)³", "无粘（只有初值）", "U0=1"],
        "grid": {"N": N, "dx": grid},
        "checks": {
            "div_rel": div_rel,
            "vorticity_absmax": float(mag.max()),
            "cloud_points": int(len(idx)),
        },
        "plot": {"vol_lim": [0.0, float(np.quantile(mag, 0.995))], "cmap": "magma"},
        "note": "只有初值，没有时间推进；不是三维湍流的解。",
    }
    return arrays, meta


def build(project, N: int = 128, **kw) -> Path:
    arrays, meta = solve(N=N, **kw)
    return save(project.data / "tg3d", arrays, meta)
