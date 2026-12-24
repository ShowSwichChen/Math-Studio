"""SU(2) 单格点精确群积分（源 F 节）：dμ=(2/π)sin²θ dθ，Z=2I₁(β)/β，u=∂_β lnZ=I₂/I₁。
与源讲义表逐位核对（β=0.3/0.5/1/2/4），并用直接 Haar 数值积分与 Bessel 闭式交叉检验。
边界：单 plaquette 精确积分不是四维规范场的精确解。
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

TABLE = {
    0.30: (1.011292267, 0.074720323, 2.594003168),
    0.50: (1.031577222, 0.123717928, 2.089751077),
    1.00: (1.130318208, 0.240193724, 1.426309498),
    2.00: (1.590636855, 0.433127427, 0.836723306),
    4.00: (4.879732577, 0.658047267, 0.418478515),
}


def build(project):
    betas = np.linspace(0.02, 5.0, 499)
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.where(betas > 1e-9, 2.0 * _I1(betas) / np.where(betas > 1e-9, betas, 1.0), 1.0)
        u = np.where(betas > 1e-9, _I2(betas) / _I1(betas), 0.25 * betas)
    neglogu = -np.log(np.where(u > 0, u, 1.0))

    # 直接 Haar 积分（Simpson），交叉检验闭式
    def simpson(y, h):
        return h / 3.0 * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-1:2]))

    th = np.linspace(0.0, np.pi, 20001)
    h = th[1] - th[0]
    maxrelZ = 0.0
    maxrelu = 0.0
    for bt in (0.3, 0.5, 1.0, 2.0, 4.0):
        wgt = np.exp(bt * np.cos(th)) * np.sin(th) ** 2
        Zd = (2.0 / np.pi) * simpson(wgt, h)
        Nd = (2.0 / np.pi) * simpson(wgt * np.cos(th), h)
        Zc = 2.0 * _I1(bt) / bt
        uc = _I2(bt) / _I1(bt)
        maxrelZ = max(maxrelZ, abs(Zd - Zc) / Zc)
        maxrelu = max(maxrelu, abs(Nd / Zd - uc) / uc)

    # u = ∂_β ln Z 的数值导数核对
    db = 1e-6
    table = {}
    errZ = erru = errnlu = 0.0
    for bt, (Zp, up, nlp) in TABLE.items():
        Zc = 2.0 * _I1(bt) / bt
        uc = _I2(bt) / _I1(bt)
        dlogZ = (np.log(2.0 * _I1(bt + db) / (bt + db)) - np.log(2.0 * _I1(bt - db) / (bt - db))) / (2 * db)
        table[f"beta_{bt}"] = {"Z": Zc, "u": uc, "neg_log_u": -np.log(uc), "dlogZ_numeric": float(dlogZ)}
        errZ = max(errZ, abs(Zc - Zp))
        erru = max(erru, abs(uc - up))
        errnlu = max(errnlu, abs(-np.log(uc) - nlp))

    # 强耦合主导阶：log10 W(R,R)=R² log10 u（面积项）与 log10 W(R,1)=R log10 u（周长项）
    u03 = _I2(0.3) / _I1(0.3)
    R = np.arange(1, 11, dtype=float)
    logW_area = R * R * np.log10(u03)
    logW_perim = R * np.log10(u03)

    checks = {
        "Z_table_max_abs_err_vs_source": errZ,
        "u_table_max_abs_err_vs_source": erru,
        "neglogu_table_max_abs_err_vs_source": errnlu,
        "haar_integral_vs_bessel_max_rel_Z": maxrelZ,
        "haar_integral_vs_bessel_max_rel_u": maxrelu,
        "u_equals_dlogZ_max_abs": max(abs(v["u"] - v["dlogZ_numeric"]) for v in table.values()),
        "u_over_beta_over_4_at_0p3": float(u03 / (0.3 / 4.0)),
        "Z_beta_to_zero_limit": float(2.0 * _I1(1e-6) / 1e-6),
        "identity_Z_eq_I0_minus_I2_max_abs": float(np.max(np.abs((_I0(betas) - _I2(betas)) - Z))),
        "u_monotone_increasing": bool(np.all(np.diff(u) > 0)),
        "seed": 20261203,
    }
    meta = {
        "model_kind": "exact-group-integral",
        "validation_scope": "initial-condition",
        "validation_note": "闭式（Bessel）与直接 Haar 积分、数值 β 导数三路交叉；表值与源讲义逐位吻合（<1e-9）。",
        "equation": r"Z(\beta)=\tfrac2\pi\int_0^\pi e^{\beta\cos\theta}\sin^2\theta\,d\theta=I_0-I_2=2I_1/\beta,\quad u=\partial_\beta\ln Z=I_2/I_1=\tfrac\beta4+O(\beta^3)",
        "assumptions": ["SU(2) 单个 plaquette", "标准归一化 e^{β Tr U/2}", "β=2N/g₀²；强耦合即 β≪1"],
        "units": "无量纲（格点单位）",
        "axes": {"beta": "Wilson β", "Z": "单格点配分函数", "u": "平均 plaquette I₂/I₁", "neglogu": "−log u（主导阶张力）"},
        "checks": checks,
        "table": table,
        "note": "原版 coth β − 1/β 对应另一种测度，不是这里的 SU(2) 结果；面积项 R² 与周长项 R 只扫一个方向分不出来。",
    }
    return save(project.data / "ym_su2site.npz",
                {"beta": betas, "Z": Z, "u": u, "neg_log_u": neglogu,
                 "R": R, "logW_area_RR": logW_area, "logW_perim_R1": logW_perim}, meta)
