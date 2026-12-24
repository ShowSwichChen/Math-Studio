"""数值层的 E3 证据：TG 精确对拍 + 对流守恒 + 宽带算例的预算闭合。

注意：二维 TG 的对流项恒为零（u·∇ω ≡ 0），所以它验证的是扩散算子、
FFT 与时间积分，**不验证对流**。对流单独用 ν=0 的能量守恒测试。
"""
from __future__ import annotations

import unittest

import numpy as np

from mathstudio.models import tg2d


class TaylorGreenTest(unittest.TestCase):
    def test_matches_exact_solution(self) -> None:
        _, m = tg2d.solve(ic="tg", N=64, U0=0.5, nu=0.25, t_end=1.0, render_res=64)
        c = m["checks"]
        self.assertLess(c["l2_rel_omega"], 1e-6, c)
        self.assertLess(c["l2_rel_u"], 1e-6, c)
        self.assertLess(c["div_rel"], 1e-10, c)
        self.assertLess(c["energy_budget_rel"], 1e-3, c)

    def test_decay_rate(self) -> None:
        _, m = tg2d.solve(ic="tg", N=48, U0=0.5, nu=0.25, t_end=2.0, render_res=48)
        ratio = m["checks"]["energy_ratio"]
        self.assertAlmostEqual(ratio, float(np.exp(-4 * 0.25 * 2.0)), delta=1e-6)
        self.assertLess(m["checks"]["l2_rel_omega"], 1e-6)

    def test_snapshots_land_on_frames(self) -> None:
        a, _ = tg2d.solve(ic="tg", N=32, t_end=1.0, render_res=32)
        self.assertEqual(a["t"].size, 31)
        self.assertAlmostEqual(float(a["t"][1] - a["t"][0]), 1 / 30, places=12)


class AdvectionTest(unittest.TestCase):
    def test_zero_viscosity_conserves_energy(self) -> None:
        """对流项应保能量：ν=0、无粘、失稳不会发生，E 漂移应很小。"""
        a, m = tg2d.solve(ic="turb", N=64, nu=0.0, t_end=1.0, render_res=32, seed=3)
        E = np.asarray(a["energy"])
        drift = abs(E[-1] - E[0]) / E[0]
        self.assertLess(float(drift), 5e-4, {"drift": drift, "checks": m["checks"]})
        # 谱演化不应炸：最后一帧的极值仍与初值同量级
        w = np.asarray(a["omega"], dtype=np.float64)
        self.assertLess(float(np.abs(w[-1]).max()), 6.0)

    def test_two_resolutions_agree(self) -> None:
        """自收敛：对流算子在 N=64 与 N=96 上给出的 t=1 涡量场应基本一致。

        TG 的对流项恒为零，测不到非线性耦合；这一条补上宽带算例的一致性。
        """
        a64, _ = tg2d.solve(ic="turb", N=64, nu=1e-3, t_end=1.0, render_res=64, seed=3, quiver_res=32)
        a128, _ = tg2d.solve(ic="turb", N=128, nu=1e-3, t_end=1.0, render_res=64, seed=3, quiver_res=32)
        w64 = np.asarray(a64["omega"], dtype=np.float64)[-1]
        w128 = np.asarray(a128["omega"], dtype=np.float64)[-1]
        rel = float(np.linalg.norm(w64 - w128) / np.linalg.norm(w128))
        self.assertLess(rel, 0.2, {"rel": rel})

    def test_viscous_case_budget_closes(self) -> None:
        a, m = tg2d.solve(ic="turb", N=64, nu=1e-3, t_end=1.0, render_res=32, seed=3)
        c = m["checks"]
        self.assertLess(c["div_rel"], 1e-10, c)
        self.assertLess(c["curl_rel"], 1e-10, c)
        self.assertLess(c["energy_budget_rel"], 1e-4, c)


if __name__ == "__main__":
    unittest.main(verbosity=2)
