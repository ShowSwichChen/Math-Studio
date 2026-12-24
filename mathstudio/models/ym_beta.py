"""一圈跑动耦合与尺度蒸出（源 D 节）：b=11N/6π，α(μ)=1/(b ln(μ/Λ))，Λ=μ₀e^{−1/(bα(μ₀))}。
锚点 PDG：α_s(M_Z)=0.1184, M_Z=91.1876 GeV（SU(3) 纯规范一圈解析模型）。
低能发散只是「一圈公式失效」的信号，不表示真实耦合有极点——见 claims。
"""
from __future__ import annotations

import numpy as np

from ..dataio import save


def build(project):
    N = 3
    b = 11.0 * N / (6.0 * np.pi)
    alpha_mz = 0.1184
    mz = 91.1876
    lam = mz * np.exp(-1.0 / (b * alpha_mz))

    mu = np.geomspace(1.05 * lam, 3000.0, 601)
    alpha = 1.0 / (b * np.log(mu / lam))

    # RK4 直接积分 ODE dα/dlnμ = −bα²，从 (M_Z, α_s) 双向积分，与解析式比对
    def rhs(a):
        return -b * a * a

    def rk4_from(a0, x0, xs):
        out = []
        a, x = a0, x0
        for xt in xs:
            # 若干小步走到 xt
            n = max(1, int(np.ceil(abs(xt - x) / 1e-3)))
            h = (xt - x) / n
            for _ in range(n):
                k1 = rhs(a)
                k2 = rhs(a + 0.5 * h * k1)
                k3 = rhs(a + 0.5 * h * k2)
                k4 = rhs(a + h * k3)
                a += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
                x += h
            out.append(a)
        return np.array(out)

    lnmu = np.log(mu)
    up = mu[mu >= mz]
    dn = mu[mu < mz][::-1]
    a_up = rk4_from(alpha_mz, np.log(mz), np.log(up))
    a_dn = rk4_from(alpha_mz, np.log(mz), np.log(dn))[::-1]
    alpha_ode = np.empty_like(mu)
    alpha_ode[mu >= mz] = a_up
    alpha_ode[mu < mz] = a_dn

    # 锚点无关性：换一个锚点（3 GeV，α 由同一公式给出）反解 Λ，应回到同一个 Λ
    mu0 = 3.0
    a0 = 1.0 / (b * np.log(mu0 / lam))
    lam2 = mu0 * np.exp(-1.0 / (b * a0))

    def alph(mu_):
        return 1.0 / (b * np.log(mu_ / lam))

    checks = {
        "b0_SU3": b,
        "lambda_GeV": lam,
        "alpha_at_MZ_rel_err": abs(alph(mz) - alpha_mz) / alpha_mz,
        "ode_vs_formula_max_rel_err": float(np.max(np.abs(alpha_ode - alpha) / alpha)),
        "lambda_anchor_spread_rel": abs(lam2 - lam) / lam,
        "alpha_2GeV": alph(2.0),
        "alpha_91GeV": alph(91.1876),
        "alpha_1000GeV": alph(1000.0),
        "monotone_decreasing": bool(np.all(np.diff(alpha) < 0)),
        "two_loop_like_ratio_b_over_2": b / 2.0,
    }
    meta = {
        "model_kind": "one-loop-running",
        "validation_scope": "initial-condition",
        "validation_note": "一圈解析式与 RK4 数值积分互相核对；Λ 与锚点无关到机器精度。适用边界：SU(3) 一圈解析模型，不用其低能发散推断真实质量间隙。",
        "equation": r"dg/dln\mu=-(11N/48\pi^2)g^3,\ \ d\alpha/dln\mu=-b\alpha^2,\ b=11N/(6\pi),\ \alpha(\mu)=\alpha(\mu_0)/(1+b\alpha(\mu_0)\ln(\mu/\mu_0))=1/(b\ln(\mu/\Lambda))",
        "assumptions": ["纯规范 SU(3)，无费米子", "忽略 O(g^5)/O(α^3) 高阶项", "α_s(M_Z)=0.1184, M_Z=91.1876 GeV (PDG)"],
        "units": "GeV（物理能标）；α 无量纲",
        "axes": {"mu": "能标 μ (GeV, 对数轴)", "alpha": "α(μ)=g²/4π"},
        "checks": checks,
        "note": "Λ 是积分常数：量子理论自己蒸出的尺度。它不等于胶球质量，也不是严格谱间隙（源 D 节边界声明）。",
    }
    return save(project.data / "ym_beta.npz",
                {"mu": mu, "alpha": alpha, "alpha_ode": alpha_ode}, meta)
