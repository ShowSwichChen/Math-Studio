"""Osterwalder–Schrader 反射正性的可算版本（源 G/H 口径）。

两条独立的可校验路径：
(1) 真实格点高斯理论：时间格点 n=0..N，作用量由 Q 给出，协方差 C=Q⁻¹；
    反射面在 n0，反射 Θn=2n0−n；反射矩阵 M[a,b]=C[a,Θb]（a,b 在左半）。
    正常理论 Q=−D²+ω² ⇒ M 半正定；高阶导数（Lee–Wick 鬼）理论
    Q=(−D²+m1²)(−D²+m2²) ⇒ M 出现负本征值，反射正性失效。
(2) 谱表示机制：施温格函数 S(t)=Σ w_n e^{−E_n t} 的 Hankel 矩阵
    [S(t_a+t_b)]。全部权重 w_n>0 ⇔ 半正定；把一个权重取负（鬼）⇒ 负本征值。
"""
from __future__ import annotations

import numpy as np

from ..dataio import save

SEED = 20261205
N = 24
N0 = N // 2
OMEGA2 = (0.05, 0.2, 0.6, 2.0, 8.0)
GHOST_PAIRS = ((0.6, 4.0), (0.3, 2.0), (1.0, 9.0), (0.2, 0.8))


def kinetic(n_sites: int) -> np.ndarray:
    """一维时间格点上的 −D²（Dirichlet 端点），即三对角 2/−1。"""
    Q = np.zeros((n_sites, n_sites))
    for i in range(n_sites):
        Q[i, i] = 2.0
        if i > 0:
            Q[i, i - 1] = -1.0
        if i < n_sites - 1:
            Q[i, i + 1] = -1.0
    return Q


def reflection_matrix(Q: np.ndarray, n0: int) -> np.ndarray:
    C = np.linalg.inv(Q)
    idx = [2 * n0 - b for b in range(n0)]
    return C[:n0, idx]


def build(project):
    Q0 = kinetic(N + 1)
    eye = np.eye(N + 1)

    good_mins, good_negs, bad_mins, bad_negs = [], [], [], []
    sym_good, sym_bad = 0.0, 0.0
    M_ref = None
    ev_ref = None

    for w2 in OMEGA2:
        M = reflection_matrix(Q0 + w2 * eye, N0)
        Ms = 0.5 * (M + M.T)
        ev = np.linalg.eigvalsh(Ms)
        good_mins.append(float(ev.min()))
        good_negs.append(int(np.sum(ev < -1e-12)))
        sym_good = max(sym_good, float(np.max(np.abs(M - M.T))))
        if abs(w2 - 0.6) < 1e-12:
            M_ref, ev_ref = Ms.copy(), ev.copy()

    for m1, m2 in GHOST_PAIRS:
        Qb = (Q0 + m1 * eye) @ (Q0 + m2 * eye)
        M = reflection_matrix(Qb, N0)
        Ms = 0.5 * (M + M.T)
        ev = np.linalg.eigvalsh(Ms)
        bad_mins.append(float(ev.min()))
        bad_negs.append(int(np.sum(ev < -1e-12)))
        sym_bad = max(sym_bad, float(np.max(np.abs(M - M.T))))

    # ---------- (2) 谱表示机制 ----------
    E = np.array([1.0, 2.5, 4.1, 5.8])
    w_pos = np.array([0.55, 0.28, 0.12, 0.05])
    w_ghost = w_pos.copy()
    w_ghost[0] = -float(np.max(w_pos))  # 最低能级上的负模（幽灵）residue
    ts = np.linspace(0.0, 3.0, 61)
    S_pos = np.array([float(np.sum(w_pos * np.exp(-E * t))) for t in ts])
    S_ghost = np.array([float(np.sum(w_ghost * np.exp(-E * t))) for t in ts])

    def hankel_min(s_vals: np.ndarray, k: int = 6) -> float:
        M = np.array([[s_vals[i + j] for j in range(k)] for i in range(k)])
        return float(np.linalg.eigvalsh(0.5 * (M + M.T)).min())

    hankel_pos_min = hankel_min(S_pos)
    hankel_ghost_min = hankel_min(S_ghost)

    # 单调衰减的施温格函数给出半正定 Hankel：另用一条纯单指数验证
    S_one = np.exp(-1.3 * ts)
    hankel_one_min = hankel_min(S_one)

    checks = {
        "good_min_eigenvalue_w0p6": float(ev_ref.min()) if ev_ref is not None else None,
        "good_min_eigenvalue_min_over_masses": float(min(good_mins)),
        "good_negative_eigenvalue_count_total": int(sum(good_negs)),
        "good_psd_across_masses": bool(all(m >= -1e-10 for m in good_mins)),
        "good_symmetry_max_abs_diff": float(sym_good),
        "bad_min_eigenvalue_min_over_pairs": float(min(bad_mins)),
        "bad_negative_eigenvalue_count_total": int(sum(bad_negs)),
        "bad_fails_across_pairs": bool(all(m < -1e-9 for m in bad_mins)),
        "bad_symmetry_max_abs_diff": float(sym_bad),
        "time_lattice_sites": N + 1,
        "reflection_plane": N0,
        "reflection_matrix_size": N0,
        "hankel_positive_weights_min_eigenvalue": hankel_pos_min,
        "hankel_single_exponential_min_eigenvalue": hankel_one_min,
        "hankel_ghost_min_eigenvalue": hankel_ghost_min,
        "hankel_mechanism_works": bool(hankel_pos_min > -1e-10 and hankel_ghost_min < -1e-3),
    }
    meta = {
        "model_kind": "reflection-positivity-check",
        "validation_scope": "initial-condition",
        "validation_note": "静态构造算例：由给定的格点规模、反射面与质量参数直接算出反射矩阵与谱函数，不做时间演化、不做拟合；正定性是线性代数事实，四维杨–米尔斯的反射正定仍是未解问题"
                           "用来说明反射正性是什么、以及它为什么会失效；"
                           "它不证明 SU(2) 格点理论满足反射正性（那是定理级事实，见 G.2 口径）。",
        "equation": r"M_{ab}=\langle\phi_a\,\Theta\phi_b\rangle,\quad \Theta n=2n_0-n;",
        "assumptions": ["高斯（自由）理论，协方差 C=Q⁻¹",
                        "时间格点 Dirichlet 端点，N=24，反射面在 n0=12",
                        "鬼理论取两个 Klein–Gordon 算子的乘积（四阶导数 ⇒ Lee–Wick 型）",
                        "谱部分支：E_n 与权重 w_n 为示意数值"],
        "units": "无量纲（格点单位）",
        "axes": {"eval": "反射矩阵本征值", "t": "欧氏时间（格点单位）"},
        "checks": checks,
        "note": "反射正性 = 「反射后的两点函数构成的矩阵半正定」。它把「有正定的希尔伯特空间」"
                "翻译成「可检验的矩阵条件」；高阶导数理论在这里露馅。",
    }
    return save(project.data / "ym_os_reflection.npz",
                {"t": ts, "S_positive": S_pos, "S_ghost": S_ghost,
                 "M_good": M_ref, "evals_good": ev_ref,
                 "mass_grid": np.array(OMEGA2), "good_min_eigs": np.array(good_mins),
                 "ghost_pairs": np.array(GHOST_PAIRS), "bad_min_eigs": np.array(bad_mins)},
                meta)
