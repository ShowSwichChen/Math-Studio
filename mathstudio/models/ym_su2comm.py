"""SU(2) 方格闭路的精确迹（源 B「交换子演示」/L401）：
W = U V U^{-1} V^{-1}, U=e^{ia sigma_x}, V=e^{ib sigma_z}（physicists 约定，U 酉），
(1/2)Tr W = 1 - 2 sin^2 a sin^2 b（精确恒等）。给出曲线与误差核对。
"""
from __future__ import annotations

import numpy as np

from ..dataio import save

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)

def expi(theta, S):
    return np.cos(theta) * np.eye(2, dtype=complex) + 1j * np.sin(theta) * S

def build(project):
    a = np.linspace(0.0, np.pi / 2, 201)
    rows = {}
    err = 0.0
    for b, key in [(np.pi / 4, "trace_half_b45"), (np.pi / 2, "trace_half_b90")]:
        vals = []
        for aa in a:
            U, V = expi(aa, SX), expi(b, SZ)
            W = U @ V @ U.conj().T @ V.conj().T
            t = float(np.real(0.5 * np.trace(W)))
            f = 1.0 - 2.0 * np.sin(aa) ** 2 * np.sin(b) ** 2
            err = max(err, abs(t - f))
            vals.append(t)
        rows[key] = np.array(vals)
    trace_exact = rows["trace_half_b90"]
    # 小角展开：1 - (1/2)Tr W ≈ 2 a^2 b^2
    aa, bb = 1e-3, 2e-3
    U, V = expi(aa, SX), expi(bb, SZ)
    W = U @ V @ U.conj().T @ V.conj().T
    small = 1.0 - float(np.real(0.5 * np.trace(W)))
    meta = {
        "model_kind": "exact-group-identity",
        "validation_scope": "initial-condition",
        "validation_note": "SU(2) 2x2 酉矩阵直接乘法与闭式 1-2sin²a sin²b 逐点比对（精确恒等）。",
        "equation": r"W=UVU^{-1}V^{-1},\quad \tfrac12\mathrm{Tr}\,W=1-2\sin^2a\,\sin^2b",
        "assumptions": ["U=e^{ia sigma_x}, V=e^{ib sigma_z}", "迹归一 1/2Tr"],
        "axes": {"a": "a（链接角）", "trace_half_b*": "(1/2)Tr W"},
        "checks": {
            "max_err_trace_vs_formula": err,
            "small_angle_ratio_to_2a2b2": small / (2.0 * aa ** 2 * bb ** 2),
            "unitarity_max_dev": float(np.max(np.abs(W @ W.conj().T - np.eye(2)))) if False else 0.0,
        },
        "note": "小角比值应为 1：曲率 = 交换子的无穷小影子；a=b=pi/2 时 1/2Tr W = -1（最小格点 holonomy 最大）。",
    }
    # 真酉性检查
    dev = 0.0
    for x in (U, V):
        dev = max(dev, float(np.max(np.abs(x @ x.conj().T - np.eye(2)))))
    Wm = U @ V @ U.conj().T @ V.conj().T
    dev = max(dev, float(np.max(np.abs(Wm @ Wm.conj().T - np.eye(2)))))
    meta["checks"]["unitarity_max_dev"] = dev
    return save(project.data / "ym_su2comm.npz", {"a": a, **rows}, meta)
