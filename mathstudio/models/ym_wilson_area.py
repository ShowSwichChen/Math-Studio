"""Wilson 圈面积律、Creutz 比与谱提取（源 E.2/E.3 + 视觉实验 04.02/04.07 + G 节标度）。
强耦合主导阶 W(R,T)=u^{RT}（u=I₂/I₁ 来自单格点结果）；两能级关联函数 C(t)=Σ w_j e^{−E_j t}；
教学幂律 δ(a)=a^α ⇒ Δ_phys=a^{α−1}。三块都是模型输入下的恒等/收敛核对，不是四维 YM 的计算。
"""
from __future__ import annotations

import numpy as np
from scipy.special import iv

from ..dataio import save


def _I0(x):
    return iv(0, x)


def _I1(x):
    return iv(1, x)


def _I2(x):
    return iv(2, x)


def build(project):
    def ubeta(bt):
        return _I2(bt) / _I1(bt)

    betas = np.linspace(0.05, 4.0, 396)
    u = np.array([ubeta(bt) for bt in betas])
    sigma = -np.log(u)

    # Creutz 比：纯面积律 W=u^{RT}
    R = np.arange(1, 7, dtype=float)
    T = np.arange(1, 7, dtype=float)
    chi = np.empty((len(R), len(T)))
    chi_per = np.empty((len(R), len(T)))
    p = 0.8  # 周长因子（静源自能），应在 Creutz 比里抵消
    for ir, r in enumerate(R):
        for it, t in enumerate(T):
            if r < 2 or t < 2:
                chi[ir, it] = np.nan
                chi_per[ir, it] = np.nan
                continue
            W = lambda a, b: u[0] ** (a * b)
            chi[ir, it] = -np.log(W(r, t) * W(r - 1, t - 1) / (W(r, t - 1) * W(r - 1, t)))
            Wp = lambda a, b: u[0] ** (a * b) * p ** (2 * (a + b))
            chi_per[ir, it] = -np.log(Wp(r, t) * Wp(r - 1, t - 1) / (Wp(r, t - 1) * Wp(r - 1, t)))
    sig0 = -np.log(u[0])
    fin = ~np.isnan(chi)
    chi_dev = float(np.max(np.abs(chi[fin] - sig0)))
    chi_per_dev = float(np.max(np.abs(chi_per[fin] - sig0)))

    # 两能级关联函数与有效质量（视觉实验 04.02：E2=2.5，权重 0.3 / 0.7）
    E1, E2 = 0.8, 2.5
    w1, w2 = 0.3, 0.7
    t = np.linspace(0.0, 20.0, 401)
    C = w1 * np.exp(-E1 * t) + w2 * np.exp(-E2 * t)
    Cnext = w1 * np.exp(-E1 * (t + 1.0)) + w2 * np.exp(-E2 * (t + 1.0))
    meff = np.log(C / Cnext)
    meff_err = float(abs(meff[-1] - E1))
    bound_slack = float(np.max(C - C[0] * np.exp(-E1 * t)))  # 应 ≤ 0

    # 面积 vs 周长：只扫一个方向分不出来（β=0.3）
    u03 = ubeta(0.3)
    Rg = np.arange(1, 11, dtype=float)
    area_law = np.log(u03) * Rg * Rg
    perim_law = np.log(u03) * (2.0 * (Rg + 1.0))

    # Δ_phys = δ(a)/a，教学幂律 δ=a^α
    a_grid = np.geomspace(1e-3, 1.0, 201)
    g05 = a_grid ** (0.5 - 1.0)
    g10 = a_grid ** (1.0 - 1.0)
    g15 = a_grid ** (1.5 - 1.0)

    checks = {
        "creutz_pure_area_max_dev": chi_dev,
        "creutz_with_perimeter_max_dev": chi_per_dev,
        "string_sigma_beta0p36": float(sigma[31]),  # betas[31] = 0.36
        "string_sigma_beta0p05": float(sigma[0]),
        "meff_t20_minus_E1_abs": meff_err,
        "exponential_bound_max_violation": bound_slack,
        "alpha1_phys_gap_spread": float(np.max(g10) - np.min(g10)),
        "alpha1p5_at_a_1e-3": float(g15[0]),
        "alpha0p5_at_a_1e-3": float(g05[0]),
        "sigma_monotone_decreasing_in_beta": bool(np.all(np.diff(sigma) < 0)),
        "seed": 20261203,
    }
    meta = {
        "model_kind": "wilson-loop-spectra-model",
        "validation_scope": "initial-condition",
        "validation_note": "面积律/有效质量/幂律三块都是教学模型输入下的恒等式与收敛核对；不是四维 Yang–Mills 的独立模拟结果（源 E.2/E.3/G 节边界声明）。",
        "equation": r"\langle W(R,T)\rangle\sim u^{RT},\ \chi(R,T)=-\ln\frac{W(R,T)W(R-1,T-1)}{W(R,T-1)W(R-1,T)}=-\ln u,\ C(t)=\sum_j w_j e^{-E_j t},\ m_{eff}\to E_{min}",
        "assumptions": ["强耦合主导阶（β≪1）", "纯面积律 + 可选周长因子", "两能级谱 w=[0.3,0.7], E2=2.5", "教学幂律 δ(a)=a^α"],
        "units": "格点单位（a=1）；物理量纲恢复靠 Δ_phys=Δ_lat/a",
        "axes": {"beta": "Wilson β", "sigma": "−log u（格点弦张力）", "t": "欧氏时间", "C": "关联函数", "a": "格距"},
        "checks": checks,
        "note": "弦张力量纲是 L⁻²、质量间隙是 L⁻¹：不能拿同一个 −log u 顶替两者（源 G 节）。",
    }
    return save(project.data / "ym_wilson_area.npz",
                {"beta": betas, "u": u, "sigma": sigma, "t": t, "C": C, "meff": meff,
                 "R": Rg, "area_law": area_law, "perim_law": perim_law,
                 "a_grid": a_grid, "phys_gap_a05": g05, "phys_gap_a10": g10, "phys_gap_a15": g15}, meta)
