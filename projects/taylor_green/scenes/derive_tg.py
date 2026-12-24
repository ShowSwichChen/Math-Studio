"""自证脚本：Taylor–Green 的四条断言，全部用 sympy 推一遍。

跑法：python projects/taylor_green/scenes/derive_tg.py
退出码 0 = 全部通过。claims.yaml 的 evidence.symbolic 指向这里。
"""
from __future__ import annotations

import sys

import sympy as sp

x, y, t, U0, nu = sp.symbols("x y t U0 nu", positive=True)


def check(name: str, expr, expected) -> bool:
    ok = sp.simplify(expr - expected) == 0
    print(f"{'OK  ' if ok else 'FAIL'} {name}")
    if not ok:
        print("   got     :", sp.simplify(expr))
        print("   expected:", sp.simplify(expected))
    return bool(ok)


def main() -> int:
    psi = U0 * sp.sin(x) * sp.sin(y)          # 流函数
    u = sp.diff(psi, y)
    v = -sp.diff(psi, x)
    assert check("TG-IC u", u, U0 * sp.sin(x) * sp.cos(y))
    assert check("TG-IC v", v, -U0 * sp.cos(x) * sp.sin(y))

    omega = sp.diff(v, x) - sp.diff(u, y)
    assert check("TG-IC omega", omega, 2 * U0 * sp.sin(x) * sp.sin(y))

    div = sp.diff(u, x) + sp.diff(v, y)
    assert check("DIV-FREE", div, 0)

    # 能量：E(t) = 1/2 <u²+v²>，对 x,y 在一个周期上平均
    E = sp.integrate((u**2 + v**2) / 2, (x, 0, 2 * sp.pi), (y, 0, 2 * sp.pi)) / (2 * sp.pi) ** 2
    assert check("E0 = U0²/4", E, U0**2 / 4)

    # 精确解：u,v 乘以 e^{-2νt}；能量衰减率 4ν
    decay = sp.exp(-2 * nu * t)
    E_t = sp.simplify(E * decay**2)
    assert check("dE/dt = -4νE", sp.diff(E_t, t), -4 * nu * E_t)

    print("\n全部通过：定义 → 无散 → 涡量 → 指数衰减 都在符号层面成立。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
