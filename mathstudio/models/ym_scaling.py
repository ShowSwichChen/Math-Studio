"""渐进自由给出的尺度变换（源 G 口径）：格点间距 a(β) 与两条轨迹。

约定（写在 assumptions 里）：SU(2) Wilson 作用量 β=4/g₀²，α₀=g₀²/(4π)=1/(πβ)；
单圈跑动 dα/dlnμ = −bα²，b=11N/(6π)（N=2）；于是 a(β)·Λ = exp(−1/(bα₀))。
两条轨迹：
  轨迹一（外推）：固定 Δ_lat=1 ⇒ Δ_phys=Δ_lat/a(β) 随 β→∞ 发散；
  轨迹二（正确的连续极限）：让 Δ_lat(β)=Δ_target·a(β) ⇒ Δ_phys 与 β 无关。
校验：a(β) 由闭式给出，另用跑动方程的数值积分独立复算对数尺度比；
      轨迹二的散布（机器精度）、轨迹一的放大倍数、插值出 a=10⁻³ 的 β。
"""
from __future__ import annotations

import numpy as np

from ..dataio import save

N_COL = 2
B_COEF = 11.0 * N_COL / (6.0 * np.pi)     # dα/dlnμ = −bα²
BETA_MIN, BETA_MAX, NB = 1.0, 5.0, 401


def alpha0(beta: float) -> float:
    return 1.0 / (np.pi * beta)


def log_a(beta: float) -> float:
    """ln(aΛ) = −1/(bα₀) = −πβ/b。"""
    return -1.0 / (B_COEF * alpha0(beta))


def build(project):
    betas = np.linspace(BETA_MIN, BETA_MAX, NB)
    a = np.exp(log_a(betas))
    alphas = 1.0 / (np.pi * betas)

    # 独立复算：ln a(β1) − ln a(β2) = ∫_{α(β2)}^{α(β1)} dα/(bα²)
    def log_ratio_numeric(b1: float, b2: float) -> float:
        a1, a2 = alpha0(b1), alpha0(b2)
        lo, hi = min(a1, a2), max(a1, a2)
        grid = np.linspace(lo, hi, 200001)
        I = float(np.trapezoid(1.0 / (B_COEF * grid ** 2), grid))   # = ln(μ_hi / μ_lo)
        # α 大 ↔ 能标高 ↔ a 大：α1>α2 时 ln a(β1)−ln a(β2) = +I
        return I if a1 > a2 else -I

    closed = [(b1, b2, log_a(b1) - log_a(b2)) for b1, b2 in
              ((1.2, 3.4), (2.4, 1.1), (1.0, 5.0), (2.5, 2.6), (3.9, 4.7))]
    integ_max_abs = max(abs(log_ratio_numeric(b1, b2) - diff) for b1, b2, diff in closed)

    # 轨迹一：固定 Δ_lat
    delta_lat_1 = np.ones_like(betas)
    delta_phys_1 = delta_lat_1 / a
    traj1_ratio = float(delta_phys_1[-1] / delta_phys_1[0])
    traj1_monotone = bool(np.all(np.diff(delta_phys_1) > 0))

    # 轨迹二：Δ_lat(β) = Δ_target · a(β) ⇒ Δ_phys 恒定
    delta_target = 1.0
    delta_lat_2 = delta_target * a
    delta_phys_2 = delta_lat_2 / a
    traj2_spread = float(delta_phys_2.max() - delta_phys_2.min())

    # 插值出 a=1e-3 与 a=1e-2 的 β，并与闭式解比较
    def beta_for_a(target: float) -> float:
        ln_a = np.log(a)[::-1]          # np.log(a) 随 β 递减，插值要递增的自变量
        return float(np.interp(np.log(target), ln_a, betas[::-1]))

    beta_a1e3 = beta_for_a(1e-3)
    beta_a1e2 = beta_for_a(1e-2)
    beta_closed = lambda target: -np.log(target) * B_COEF / np.pi
    beta_dev_a1e3 = abs(beta_a1e3 - float(beta_closed(1e-3)))
    beta_dev_a1e2 = abs(beta_a1e2 - float(beta_closed(1e-2)))

    # 相邻数量级需要多少 Δβ（写进旁白用的数字）
    dbeta_per_decade = float(np.log(10.0) * B_COEF / np.pi)
    shrink_2p4_to_1p1 = float(np.exp(log_a(1.1) - log_a(2.4)))

    checks = {
        "b_coefficient": float(B_COEF),
        "slope_log_a_vs_beta": float(-np.pi / B_COEF),
        "d_beta_per_log_a": float(-B_COEF / np.pi),
        "a_monotone_decreasing": bool(np.all(np.diff(a) < 0)),
        "closed_form_vs_ode_integration_max_abs_dev": float(integ_max_abs),
        "ode_integration_agrees": bool(integ_max_abs < 1e-6),
        "traj1_diverges_ratio_beta_1_to_5": traj1_ratio,
        "traj1_monotone_increasing": traj1_monotone,
        "traj2_physical_gap_spread": traj2_spread,
        "traj2_invariant": bool(traj2_spread < 1e-12),
        "beta_for_a_1e-3": beta_a1e3,
        "beta_for_a_1e-2": beta_a1e2,
        "beta_interpolation_vs_closed_form_max_dev": float(max(beta_dev_a1e3, beta_dev_a1e2)),
        "beta_per_decade_of_a": dbeta_per_decade,
        "a_shrink_factor_beta_2p4_to_1p1": shrink_2p4_to_1p1,
        "alpha0_at_beta_2p4": float(alpha0(2.4)),
        "alpha0_at_beta_1p1": float(alpha0(1.1)),
    }
    meta = {
        "model_kind": "asymptotic-freedom-scaling",
        "validation_scope": "initial-condition",
        "validation_note": "单圈跑动的解析式 + 跑动方程的独立数值积分；"
                           "它说明「沿哪条轨迹走」决定间隙是发散还是守恒，"
                           "不涉及非微扰的格点数据，也不证明存在一个真实的轨迹。",
        "equation": r"a(\beta)\Lambda=\exp\!\left(-\frac{1}{b\alpha_0}\right),\quad \alpha_0=\frac{1}{\pi\beta},\ b=\frac{11N}{6\pi}",
        "assumptions": ["SU(2) Wilson 作用量，弱耦合匹配 β=4/g₀²，α₀=g₀²/(4π)",
                        "单圈跑动 dα/dlnμ=−bα²，b=11N/(6π)，N=2（忽略高阶与味阈值）",
                        f"β 网格 {BETA_MIN}..{BETA_MAX}，{NB} 点"],
        "units": "a 以 Λ⁻¹ 为单位；Δ 同为格点/物理两栏",
        "axes": {"beta": "格点耦合 β", "a": "格点间距 aΛ", "delta": "间隙"},
        "checks": checks,
        "note": "同一组 β，两种走法：固定格点间隙 ⇒ 物理间隙随 β 发散；"
                "让格点间隙跟着 a(β) 缩小 ⇒ 物理间隙保持不变。连续极限是后者。",
    }
    return save(project.data / "ym_scaling.npz",
                {"beta": betas, "a": a, "alpha": alphas,
                 "delta_phys_traj1": delta_phys_1, "delta_phys_traj2": delta_phys_2,
                 "delta_lat_traj2": delta_lat_2},
                meta)
