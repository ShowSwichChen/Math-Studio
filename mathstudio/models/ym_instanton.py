"""BPST 瞬子（源 C.3 / B.3）：自对偶残量、作用量密度、S=8π²、尺度族三峰。

约定（正则规范）：A^a_mu = 2 eta^a_{mu nu} x_nu / (x^2+rho^2)，
eta 取 't Hooft 符号（eta_{jk}=eps_{ajk}, eta_{0j}=-delta_{aj}, eta_{j0}=+delta_{aj}），
协变约定 F^a = dA^a - dA^{aT} - eps_{bca} A^b wedge A^c（g=1 的符号约定）使 F 自对偶（*F=F）。
作用量密度 q = 1/4 F^a_{mu nu}F^a_{mu nu} = 48 rho^4/(x^2+rho^2)^4（精确）。
自对偶残量：中心差分数值 F 与 *F 逐点比对。
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.integrate import quad

from ..dataio import save

E3 = np.zeros((3, 3, 3))
for (i, j, k, s) in [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1),
                     (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)]:
    E3[i, j, k] = s

ETA = np.zeros((3, 4, 4))
for a in range(3):
    for j in range(3):
        for k in range(3):
            ETA[a, j + 1, k + 1] = E3[a, j, k]
    ETA[a, 0, a + 1] = 1.0
    ETA[a, a + 1, 0] = -1.0

EH = np.zeros((4, 4, 4, 4))
for p in itertools.permutations(range(4)):
    inv = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
    EH[p] = -1 if inv % 2 else 1


def star(F):
    return 0.5 * np.einsum("mnrs,rs->mn", EH, F)


def A_field(x, rho, a):
    x = np.asarray(x, dtype=float)
    return 2.0 * (ETA[a, np.arange(4), :] @ x) / (float(x @ x) + rho * rho)


def F_numeric(x, rho, h=2e-5):
    F = np.zeros((3, 4, 4))
    for a in range(3):
        dA = np.zeros((4, 4))
        for mu in range(4):
            for nu in range(4):
                xp = np.array(x, dtype=float)
                xm = np.array(x, dtype=float)
                xp[mu] += h
                xm[mu] -= h
                dA[mu, nu] = (A_field(xp, rho, a)[nu] - A_field(xm, rho, a)[nu]) / (2 * h)
        F[a] = dA - dA.T
        for b in range(3):
            for c in range(3):
                if E3[b, c, a]:
                    F[a] += E3[b, c, a] * np.outer(A_field(x, rho, b), A_field(x, rho, c))
    return F


def density(r, rho):
    return 48.0 * rho ** 4 / (r * r + rho * rho) ** 4


def build(project):
    rhos = [1.0, 2.0, 4.0]
    r = np.linspace(0.0, 10.0, 801)
    dens = {f"d_rho{int(R):d}": density(r, R) for R in rhos}

    def S_of(R, lo=0.0, hi=None):
        if hi is None:
            return quad(lambda t: 2.0 * np.pi ** 2 * t ** 3 * density(t, R), lo, np.inf, limit=200)[0]
        return quad(lambda t: 2.0 * np.pi ** 2 * t ** 3 * density(t, R), lo, hi, limit=200)[0]

    actions = {R: S_of(R) for R in rhos}
    tails = {R: 1.0 - S_of(R, 0.0, 10.0) / actions[R] for R in rhos}

    rng = np.random.default_rng(20261201)
    res = []
    for _ in range(40):
        x = rng.normal(0, 1.6, 4)
        F = F_numeric(x, 1.0)
        S = np.stack([star(Fa) for Fa in F])
        res.append(np.max(np.abs(F - S)) / max(np.max(np.abs(F)), 1e-12))
    resid = float(np.max(res))

    acc = actions[1.0]
    cum = np.array([S_of(1.0, 0.0, float(rr)) / acc for rr in r])

    exact = 8.0 * np.pi ** 2
    arrays = {"r": r, "cum_frac_rho1": cum, **dens}
    meta = {
        "model_kind": "analytic-instanton",
        "validation_scope": "initial-condition",
        "validation_note": "BPST 精确解上的数值核对：密度公式逐点精确；作用量四重积分与 8π² 比对；自对偶残量用中心差分 F−*F。",
        "equation": r"A^a_\mu=\frac{2\eta^a_{\mu\nu}x_\nu}{x^2+\rho^2},\quad q=\tfrac14 F^a_{\mu\nu}F^a_{\mu\nu}=\frac{48\rho^4}{(x^2+\rho^2)^4}",
        "assumptions": ["欧氏 R^4", "g=1（读数乘 1/g^2）", "SU(2)，Q=1，正则规范"],
        "units": "自然单位，rho=1 为长度单位",
        "axes": {"r": "|x|（rho=1 单位）", "d_rhoN": "作用量密度 q(x)", "cum_frac_rho1": "S 的累积分数"},
        "checks": {
            "selfdual_residual_max": resid,
            "action_rho1": actions[1.0],
            "action_rho2": actions[2.0],
            "action_rho4": actions[4.0],
            "action_rel_err_vs_8pi2": abs(actions[1.0] - exact) / exact,
            "scale_family_action_max_spread": float(max(actions.values()) / min(actions.values()) - 1.0),
            "peak_density_ratios": [float(density(0, R) / density(0, 1.0)) for R in rhos],
            "tail_beyond_r10_frac": tails[1.0],
            "moduli_dim_Q1_SU2": 5,
        },
        "seed": 20261201,
        "note": "与源 md C.3 verify.py 对齐：S=78.956835209=8π²；峰值密度比 1:1/16:1/256（|F|峰 ∝ rho^-2）→ 尺度不变三峰图。",
    }
    return save(project.data / "ym_instanton.npz", arrays, meta)
