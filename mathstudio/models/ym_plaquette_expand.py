"""Wilson 项的 a^4 领头阶：plaquette 缺陷 1−½ReTr U_p 对连续曲率的收敛（源 H.2 逐步推导）。

A_μ(x)=Σ_a v_μ^a(x)T_a，T_a=−iσ_a/2（反厄米、无迹）；U_μ(x)=exp(aA_μ(x))，
U_p=U_1(x)U_2(x+aê1)U_1(x+aê2)†U_2(x)†。解析 F_12=∂_1A_2−∂_2A_1+[A_1,A_2]（多项式场，导数精确）。
核对：D_p(a)=1−½ReTr U_p 的 log–log 斜率应为 4，且 D_p/(a⁴/4·Tr(F†F))→1。
边界：这是光滑场上的展开核对，不是格点理论的非微扰结论。
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from ..dataio import save

SIGMA = np.array([
    [[0, 1], [1, 0]],
    [[0, -1j], [1j, 0]],
    [[1, 0], [0, -1]],
], dtype=complex)
T = np.stack([-0.5j * s for s in SIGMA])          # 生成元，反厄米、无迹
X0 = np.array([0.31, 0.73])                        # 展开点（1–2 平面）


def v(mu: int, x: np.ndarray) -> np.ndarray:
    """三个内部分量都取多项式，导数解析可得。"""
    x1, x2 = float(x[0]), float(x[1])
    if mu == 1:
        return np.array([1.0 + 0.5 * x1 - 0.3 * x2 + 0.2 * x1 * x2,
                         0.2 - 0.4 * x1 + 0.1 * x2,
                         -0.3 + 0.25 * x2 + 0.1 * x1 * x1])
    return np.array([0.7 - 0.4 * x1 + 0.6 * x2 + 0.15 * x1 * x1,
                     0.15 + 0.35 * x2,
                     0.4 + 0.1 * x1 - 0.2 * x2])


def dv(mu: int, x: np.ndarray, d: int) -> np.ndarray:
    """∂_d v_μ（d=0 对应 x1，d=1 对应 x2）。"""
    x1, x2 = float(x[0]), float(x[1])
    if mu == 1:
        if d == 0:
            return np.array([0.5 + 0.2 * x2, -0.4, 0.2 * x1])
        return np.array([-0.3 + 0.2 * x1, 0.1, 0.25])
    if d == 0:
        return np.array([-0.4 + 0.3 * x1, 0.0, 0.1])
    return np.array([0.6, 0.35, -0.2])


def A(mu: int, x: np.ndarray) -> np.ndarray:
    return np.tensordot(v(mu, x), T, axes=(0, 0))


def dA(mu: int, x: np.ndarray, d: int) -> np.ndarray:
    return np.tensordot(dv(mu, x, d), T, axes=(0, 0))


def F12(x: np.ndarray) -> np.ndarray:
    A1, A2 = A(1, x), A(2, x)
    return dA(2, x, 0) - dA(1, x, 1) + A1 @ A2 - A2 @ A1


def plaquette_defect(a: float) -> float:
    e1 = np.array([a, 0.0]); e2 = np.array([0.0, a])
    U1x = expm(a * A(1, X0))
    U2x1 = expm(a * A(2, X0 + e1))
    U1x2 = expm(a * A(1, X0 + e2))
    U2x = expm(a * A(2, X0))
    Up = U1x @ U2x1 @ U1x2.conj().T @ U2x.conj().T
    return float(1.0 - 0.5 * np.real(np.trace(Up))), Up


def build(project):
    a = np.array([0.40, 0.30, 0.20, 0.15, 0.10, 0.07, 0.05, 0.035, 0.025, 0.018,
                  0.012, 0.008, 0.005])
    Fx = F12(X0)
    dens = float(np.real(np.trace(Fx.conj().T @ Fx)))          # Tr(F†F) ≥ 0
    lead = (a ** 4) / 4.0 * dens
    defect = np.empty_like(a)
    unit_err = 0.0
    det_err = 0.0
    for i, ai in enumerate(a):
        d, Up = plaquette_defect(float(ai))
        defect[i] = d
        unit_err = max(unit_err, float(np.max(np.abs(Up @ Up.conj().T - np.eye(2)))))
        det_err = max(det_err, abs(complex(np.linalg.det(Up)) - 1.0))
    ratio = defect / lead

    # log–log 斜率：全区间与小 a 区间分别拟合
    def slope(mask):
        return float(np.polyfit(np.log(a[mask]), np.log(defect[mask]), 1)[0])

    small = a <= 0.05
    resid = ratio - 1.0
    resid_slope = float(np.polyfit(np.log(a[small]), np.log(np.abs(resid[small])), 1)[0])

    checks = {
        "defect_loglog_slope_all": slope(np.ones(len(a), dtype=bool)),
        "defect_loglog_slope_small_a": slope(small),
        "ratio_to_a4_leading_at_a_min": float(ratio[-1]),
        "ratio_to_a4_leading_at_a_max": float(ratio[0]),
        "residual_loglog_slope_small_a": resid_slope,
        "shrink_factor_a_0p4_to_0p05": float(defect[0] / defect[np.where(a == 0.05)[0][0]]),
        "expected_8_pow_4": float(8 ** 4),
        "unitarity_max_dev": unit_err,
        "det_plaquette_dev_from_1": det_err,
        "trace_F_abs": float(abs(np.trace(Fx))),
        "minus_tr_F2_vs_tr_FdaggerF_abs": float(abs(-np.real(np.trace(Fx @ Fx)) - dens)),
        "expansion_point": [float(X0[0]), float(X0[1])],
        "tr_FdaggerF_at_point": dens,
    }
    meta = {
        "model_kind": "expansion-verification",
        "validation_scope": "initial-condition",
        "validation_note": "光滑 SU(2) 场（多项式）上，用精确矩阵指数造 link，逐格距核对 plaquette 缺陷的 a^4 标度与系数 ¼Tr(F†F)。",
        "equation": r"U_p=I+a^2F_{12}+O(a^3),\quad 1-\tfrac12\mathrm{ReTr}\,U_p=\tfrac{a^4}{4}\mathrm{Tr}(F^\dagger F)+O(a^5)",
        "assumptions": ["SU(2)，生成元取 −iσ/2（反厄米）", "link 取 exp(aA_μ(x))，端点约定", "场为多项式，导数解析"],
        "units": "无量纲（格点单位）",
        "axes": {"a": "格点间距", "defect": "1−½ReTr U_p", "leading": "(a⁴/4)Tr(F†F)", "ratio": "defect / leading"},
        "checks": checks,
        "note": "系数 ¼ 来自 Tr(I)=2；β=2N/g₀² 乘上这个缺陷后 a⁴ 与格点求和恰好凑成连续 ∫d⁴x。a⁵ 余项来自端点约定，只在光滑场上成立。",
    }
    return save(project.data / "ym_plaquette_expand.npz",
                {"a": a, "defect": defect, "leading": lead, "ratio": ratio}, meta)
