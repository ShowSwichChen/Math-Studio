"""自证：三维 Taylor–Green 初值无散、且旋度就是片中画的 ω。

用法：python -m projects.taylor_green.scenes.derive_tg3d
"""
from __future__ import annotations

import sympy as sp

x, y, z = sp.symbols("x y z", real=True)
u = sp.sin(x) * sp.cos(y) * sp.cos(z)
v = -sp.cos(x) * sp.sin(y) * sp.cos(z)
w = sp.Integer(0)

div = sp.simplify(sp.diff(u, x) + sp.diff(v, y) + sp.diff(w, z))
curl = (
    sp.simplify(sp.diff(w, y) - sp.diff(v, z)),
    sp.simplify(sp.diff(u, z) - sp.diff(w, x)),
    sp.simplify(sp.diff(v, x) - sp.diff(u, y)),
)
checks = {
    "div == 0": div == 0,
    "curl_x = -cos x sin y sin z": sp.simplify(curl[0] + sp.cos(x) * sp.sin(y) * sp.sin(z)) == 0,
    "curl_y = -sin x cos y sin z": sp.simplify(curl[1] + sp.sin(x) * sp.cos(y) * sp.sin(z)) == 0,
    "curl_z = 2 sin x sin y cos z": sp.simplify(curl[2] - 2 * sp.sin(x) * sp.sin(y) * sp.cos(z)) == 0,
}
for k, ok in checks.items():
    print(("OK   " if ok else "FAIL ") + k)
print("div =", div)
if not all(checks.values()):
    raise SystemExit(1)

