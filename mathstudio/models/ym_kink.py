"""phi^4 畴壁（kink）对照样本（源 C.6 对照表的 kink 列）：
phi(x)=tanh(x/sqrt2), V=1/4(1-phi^2)^2, E=4 sqrt2 * (1/6)? 精确 E=2sqrt2/3≈0.942809。
边界扇区 pi_0(Z2)=Z：真空 -1 与 +1 不同伦 → 有质能项；对照瞬子（无连续参量的质壳粒子）。
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from ..dataio import save

def build(project):
    x = np.linspace(-14.0, 14.0, 1401)
    phi = np.tanh(x / np.sqrt(2.0))
    dphi = 1.0 / np.sqrt(2.0) / np.cosh(x / np.sqrt(2.0)) ** 2
    Vd = 0.25 * (1.0 - phi ** 2) ** 2
    Ed = 0.5 * dphi ** 2 + Vd
    def _ed(tt):
        u = abs(tt) / np.sqrt(2.0)
        e = np.exp(-2.0 * u)
        sech2 = 4.0 * e / (1.0 + e) ** 2
        th = (1.0 - e) / (1.0 + e)
        return 0.25 * sech2 * sech2 + 0.25 * (1.0 - th * th) ** 2
    E, _ = quad(_ed, 0.0, np.inf, limit=200)
    E *= 2.0
    exact = 2.0 * np.sqrt(2.0) / 3.0
    # 数值梯形积分与精确比对
    trap = float(np.trapezoid(Ed, x))
    meta = {
        "model_kind": "kink-analogy",
        "validation_scope": "initial-condition",
        "validation_note": "kink 是类比样本（非 YM 解）：能量密度梯形积分与解析 E=2√2/3 比对。",
        "equation": r"\phi(x)=\tanh(x/\sqrt2),\ E=\int[\tfrac12\phi'^2+\tfrac14(1-\phi^2)^2]dx=\tfrac{2\sqrt2}{3}",
        "assumptions": ["1+1 维实标量", "双阱势 ±1 真空"],
        "axes": {"x": "x", "phi": "场形", "Ed": "能量密度"},
        "checks": {
            "energy_trapz_vs_exact_rel": abs(trap - exact) / exact,
            "energy_quad": E,
            "vacuum_pair": [-1.0, 1.0],
        },
        "note": "对照点：kink 有解析质量、由 pi_0 分类、无尺度零模；瞬子由 pi_3 分类、有 rho 零模——见 C.6 表。",
    }
    return save(project.data / "ym_kink.npz", {"x": x, "phi": phi, "energy_density": Ed}, meta)
