"""二维 Navier–Stokes 伪谱求解器 + Taylor–Green 精确解契约。

首片只用 TG：它有精确解，可以让「数值对拍」成为实验而不是宣称。
    u = U0 sin x cos y · e^{−2νt}
    v = −U0 cos x sin y · e^{−2νt}
    ω = 2 U0 sin x sin y · e^{−2νt}
    ‖ω‖ ∝ e^{−2νt},  E = U0²/4 · e^{−4νt},  dE/dt = −ε,  ε = ν⟨ω²⟩

数值设置固定、可重现：固定 dt（避免自适应步长让对拍含混），
快照时刻恰好落在视频帧上（1/30 s），因此渲染不需要时间插值。
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

U0_DEFAULT = 0.5
NU_DEFAULT = 0.25
DT = 1.0 / 240.0
SUBSTEPS = 8  # 8 × 1/240 = 1/30 s，正好一帧


def _grid(N: int):
    L = 2 * np.pi
    x = np.arange(N) * L / N
    kx = np.fft.fftfreq(N, d=L / N) * 2 * np.pi
    KX, KY = np.meshgrid(kx, kx, indexing="xy")  # 形状 [y, x]：轴0=y，轴1=x
    K2 = KX**2 + KY**2
    K2[0, 0] = 1.0
    return L, x, KX, KY, K2


def exact_fields(x: np.ndarray, y: np.ndarray, t: float, U0: float, nu: float):
    """解析解（与数值解同一套坐标，独立计算）。"""
    X, Y = np.meshgrid(x, y, indexing="xy")
    d = np.exp(-2.0 * nu * t)
    u = U0 * np.sin(X) * np.cos(Y) * d
    v = -U0 * np.cos(X) * np.sin(Y) * d
    w = 2.0 * U0 * np.sin(X) * np.sin(Y) * d
    return u, v, w


def _initial_omega(kind: str, N: int, U0: float, seed: int = 0) -> np.ndarray:
    _, x, *_ = _grid(N)
    X, Y = np.meshgrid(x, x, indexing="xy")
    if kind == "tg":
        return np.fft.fft2(2.0 * U0 * np.sin(X) * np.sin(Y))
    if kind == "turb":
        # 在固定的小波数集合上抽样，保证不同 N 得到的是*同一个*初值场（自收敛可比）。
        rng = np.random.default_rng(seed)
        w_hat = np.zeros((N, N), dtype=np.complex128)
        kmax = 5
        for iy in range(0, kmax + 1):
            for ix in range(-kmax, kmax + 1):
                k2 = ix * ix + iy * iy
                if k2 == 0 or (iy == 0 and ix <= 0):
                    continue
                k = np.sqrt(k2)
                a = (rng.normal() + 1j * rng.normal()) * k * np.exp(-(k / 5.0) ** 2)
                w_hat[iy % N, ix % N] = a
                w_hat[(-iy) % N, (-ix) % N] = np.conj(a)
        w = np.real(np.fft.ifft2(w_hat))
        w = 0.5 * (w - w.mean()) / max(1e-12, float(np.abs(w - w.mean()).std()))
        return np.fft.fft2(w)
    raise ValueError(f"未知初始条件 {kind}")


def _block_mean(a: np.ndarray, res: int) -> np.ndarray:
    step = max(1, a.shape[0] // res)
    g = (a.shape[0] // step) * step
    return a[:g, :g].reshape(g // step, step, g // step, step).mean(axis=(1, 3))


def _rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2)))


def solve(
    ic: str = "tg",
    N: int = 192,
    U0: float = U0_DEFAULT,
    nu: float = NU_DEFAULT,
    t_end: float = 6.0,
    render_res: int = 128,
    quiver_res: int = 32,
    seed: int = 0,
) -> tuple[dict, dict]:
    """跑一次；返回 (arrays, meta)。所有数组都是 [time, y, x]。"""
    t0 = time.time()
    L, _, KX, KY, K2 = _grid(N)
    omega_hat = _initial_omega(ic, N, U0, seed)

    kmax = N // 3
    kf = np.abs(np.fft.fftfreq(N) * N)
    mask = ((kf <= kmax)[:, None] & (kf <= kmax)[None, :]).astype(float)

    def rhsv(oh: np.ndarray) -> tuple[np.ndarray, float]:
        # 只回传对流项：扩散用 Strang 分裂精确求解，避免 RK4 在高波数上失稳
        # （ν=0.25、N=192 时 dt·νK²≈8.5，超出 RK4 稳定域）。
        # ψ̂ = ω̂/K²（ω = −Δψ），u = ∂yψ，v = −∂xψ
        u = np.real(np.fft.ifft2(1j * KY * oh / K2))
        v = np.real(np.fft.ifft2(-1j * KX * oh / K2))
        dwdx = np.real(np.fft.ifft2(1j * KX * oh))
        dwdy = np.real(np.fft.ifft2(1j * KY * oh))
        adv = np.fft.fft2(u * dwdx + v * dwdy) * mask
        umax = max(float(np.abs(u).max()), float(np.abs(v).max()))
        return -adv, umax

    step = max(1, N // render_res)
    rr = N // step
    n_frames = int(round(t_end * 30))
    frames: dict[str, list] = {"u": [], "v": [], "omega": [], "u_q": [], "v_q": []}
    ts: list[float] = []
    energy: list[float] = []
    dissipation: list[float] = []
    max_div = 0.0
    max_curl = 0.0
    cfl = 0.0
    steps = 0
    t = 0.0

    def record(oh: np.ndarray) -> None:
        nonlocal max_div, max_curl
        w = np.real(np.fft.ifft2(oh))
        # ψ̂ = ω̂/K²（ω = −Δψ），u = ∂yψ，v = −∂xψ
        u = np.real(np.fft.ifft2(1j * KY * oh / K2))
        v = np.real(np.fft.ifft2(-1j * KX * oh / K2))
        frames["omega"].append(_block_mean(w, render_res).astype(np.float32))
        frames["u"].append(_block_mean(u, render_res).astype(np.float32))
        frames["v"].append(_block_mean(v, render_res).astype(np.float32))
        frames["u_q"].append(_block_mean(u, quiver_res).astype(np.float32))
        frames["v_q"].append(_block_mean(v, quiver_res).astype(np.float32))
        ts.append(t)
        energy.append(0.5 * float(np.mean(u**2 + v**2)))
        dissipation.append(nu * float(np.mean(w**2)))
        # 散度用谱导数度量（中心差分对高波数有 O((kh)²) 截断误差，会把宽带场
        # 的数值截断当成「有散」）。它检验的是输出的 u,v 就是由某个流函数生成的场。
        uh = np.fft.fft2(u)
        vh = np.fft.fft2(v)
        div = np.real(np.fft.ifft2(1j * KX * uh + 1j * KY * vh))
        max_div = max(max_div, float(np.sqrt(np.mean(div**2))))
        # 自洽性：ω 必须等于 curl(u,v) = ∂x v − ∂y u。这一条能抓住符号/轴向写反。
        curl = np.real(np.fft.ifft2(1j * KX * vh - 1j * KY * uh))
        max_curl = max(max_curl, float(np.sqrt(np.mean((curl - w) ** 2))))

    record(omega_hat)
    damp_half = np.exp(-0.5 * nu * K2 * DT)
    for _ in range(n_frames * SUBSTEPS):
        omega_hat = omega_hat * damp_half          # Strang: 半步扩散
        k1, umax = rhsv(omega_hat)
        k2, _ = rhsv(omega_hat + 0.5 * DT * k1)
        k3, _ = rhsv(omega_hat + 0.5 * DT * k2)
        k4, _ = rhsv(omega_hat + DT * k3)
        omega_hat = (omega_hat + DT / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)) * mask
        omega_hat = omega_hat * damp_half          # Strang: 后半步扩散
        dt = DT
        t = (steps + 1) * dt
        steps += 1
        cfl = max(cfl, umax * dt / (L / N))
        if steps % SUBSTEPS == 0:
            record(omega_hat)
            t = round(steps * dt, 12)

    arrays: dict[str, np.ndarray] = {
        "t": np.asarray(ts, dtype=np.float64),
        "x": np.linspace(0, L, rr, endpoint=False, dtype=np.float64),
        "y": np.linspace(0, L, rr, endpoint=False, dtype=np.float64),
        "u": np.asarray(frames["u"]),
        "v": np.asarray(frames["v"]),
        "omega": np.asarray(frames["omega"]),
        "u_q": np.asarray(frames["u_q"]),
        "v_q": np.asarray(frames["v_q"]),
        "xs_q": np.linspace(0, L, quiver_res, endpoint=False, dtype=np.float64),
        "ys_q": np.linspace(0, L, quiver_res, endpoint=False, dtype=np.float64),
        "energy": np.asarray(energy, dtype=np.float64),
        "dissipation": np.asarray(dissipation, dtype=np.float64),
    }

    # ---- 解析解（同网格、同物理时刻、独立计算）----
    ue, ve, we = [], [], []
    for tt in arrays["t"]:
        eu, ev, ew = exact_fields(arrays["x"], arrays["y"], float(tt), U0, nu)
        ue.append(eu.astype(np.float32))
        ve.append(ev.astype(np.float32))
        we.append(ew.astype(np.float32))
    arrays["u_exact"] = np.asarray(ue)
    arrays["v_exact"] = np.asarray(ve)
    arrays["omega_exact"] = np.asarray(we)

    # ---- 误差（离散 RMS 相对误差，分母用同一时刻解析场）----
    def rel(field: str) -> float:
        num = arrays[field].astype(np.float64)
        ref = arrays[field + "_exact"].astype(np.float64)
        out = 0.0
        for i in range(num.shape[0]):
            out = max(out, float(np.sqrt(np.mean((num[i] - ref[i]) ** 2)) / max(1e-30, _rms(ref[i]))))
        return out

    l2_u, l2_v, l2_w = rel("u"), rel("v"), rel("omega")

    # ---- 散度与能量预算 ----
    E = arrays["energy"]
    Z = arrays["dissipation"]
    kref = 1.0
    u0_rms = _rms(arrays["u_exact"][0])
    div_rel = max_div / (kref * max(1e-30, u0_rms))
    curl_rel = max_curl / (kref * max(1e-30, u0_rms))
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (Z[1:] + Z[:-1]) * np.diff(arrays["t"]))])
    budget = float(np.max(np.abs(E - E[0] + integ)) / max(1e-30, E[0]))

    meta = {
        "schema_version": "1.0",
        "model_kind": "numerical",
        "validation_state": "verified",
        "validation_scope": "time-dependent",
        "validation_note": "Taylor–Green 精确解对拍（t∈[0,6]，N=%d，固定 dt）" % N,
        "equation": r"\partial_t\omega + u\cdot\nabla\omega = \nu\Delta\omega,\quad \nabla\cdot u=0,\quad u=(\partial_y\psi,-\partial_x\psi),\quad \Delta\psi=\omega",
        "ic": f"Taylor–Green 涡：\u03c9(0) = 2U0 sin x sin y，U0={U0}",
        "assumptions": ["二维（z 均匀）", "不可压", "常粘性", "周期边界 [0,2π)²", "无外力", "k=1"],
        "discretization": "Fourier 伪谱 + 2/3 去混叠 + RK4",
        "grid": {"N": N, "L": round(L, 12), "dx": L / N, "render_res": int(rr), "quiver_res": int(quiver_res)},
        "dt": {"scheme": "fixed", "dt": DT, "substeps_per_frame": SUBSTEPS, "frames": n_frames},
        "fidelity": "V3",
        "model": {"U0": U0, "nu": nu, "t_end": t_end, "k": 1},
        "axes": {"order": "time,y,x", "coords": "x,y ∈ [0,2π)", "vorticity_sign": "∂x v − ∂y u"},
        "units": "无量纲",
        "norms": {
            "div": "max_t RMS(∇·u) / (k·RMS(u(0)))，RMS = sqrt(mean(·²))",
            "error": "max_t RMS(num−exact) / RMS(exact)，同一网格、同一时刻",
            "budget": "max_t |E(t)−E(0)+∫ε| / E(0)，∫ε 用快照梯形积分",
        },
        "seed": seed,
        "solver": {"name": "ns2d-ps", "numpy": np.__version__},
        "checks": {
            "l2_rel_u": l2_u,
            "l2_rel_v": l2_v,
            "l2_rel_omega": l2_w,
            "div_rel": div_rel,
            "div_abs": max_div,
            "curl_rel": curl_rel,
            "energy_budget_rel": budget,
            "cfl_max": cfl,
            "timesteps": steps,
            "energy_peak": float(E[0]),
            "energy_final": float(E[-1]),
            "energy_ratio": float(E[-1] / E[0]),
            "analytic_energy_ratio": float(np.exp(-4 * nu * t_end)),
            "vorticity_absmax": float(np.abs(arrays["omega"]).max()),
            "wall_seconds": round(time.time() - t0, 2),
        },
        "interpolation": "none：快照时刻与 30fps 帧对齐（Δt=1/30 s）",
        "note": "数值解，V3；只在 TG 精确解的意义上验证，不构成一般非线性算子正确性，也不构成对任何未解问题的断言。",
        "plot": {"vort_lim": float(np.ceil(np.abs(arrays["omega"]).max() * 10) / 10), "cmap": "RdBu_r"},
    }
    return arrays, meta


def check_exact(N: int = 96, nu: float = NU_DEFAULT, U0: float = U0_DEFAULT, t_end: float = 2.0) -> dict:
    arrays, meta = solve(ic="tg", N=N, U0=U0, nu=nu, t_end=t_end, render_res=64, quiver_res=16)
    return {k: meta["checks"][k] for k in ("l2_rel_omega", "div_rel", "energy_budget_rel")} | {
        "N": N,
        "nu": nu,
        "U0": U0,
        "snapshots": int(arrays["t"].size),
    }


def build(project) -> Path:
    from .. import dataio

    m = project.cfg.get("model", {})
    arrays, meta = solve(
        ic=m.get("ic", "tg"),
        N=m.get("N", 192),
        U0=m.get("U0", U0_DEFAULT),
        nu=m.get("nu", NU_DEFAULT),
        t_end=m.get("t_end", 6.0),
        render_res=m.get("render_res", 128),
        quiver_res=m.get("quiver_res", 32),
        seed=m.get("seed", 0),
    )
    p = dataio.save(project.data / "tg.npz", arrays, meta)
    c = meta["checks"]
    print(f"  data     ->  {p}")
    print(f"  快照 {arrays['omega'].shape[0]} 帧  {arrays['omega'].shape[1]}²")
    print(f"  L2(ω) 相对误差 {c['l2_rel_omega']:.2e}   div_rel {c['div_rel']:.2e}   "
          f"能量预算 {c['energy_budget_rel']:.2e}   CFL {c['cfl_max']:.3f}   {c['wall_seconds']}s")
    return p
