"""数据契约：数学模型 → NPZ 数组 + 元数据。视觉层只读这份东西。

meta.json 里必须写清楚"这个数据是什么、怎么来的、可信到什么程度"：
    equation / assumptions / discretization / grid / dt / checks / fidelity
视觉层据此画图，质检层据此判断能不能声称 V3。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Dataset:
    path: Path
    arrays: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def files(self) -> list[str]:
        return sorted(self.arrays)

    def __getitem__(self, key: str):
        return self.arrays[key]

    def get(self, key: str, default=None):
        return self.arrays.get(key, default)

    @property
    def fidelity(self) -> str:
        return str(self.meta.get("fidelity", "V0"))


def save(path: str | Path, arrays: dict, meta: dict) -> Path:
    import numpy as np

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    meta = dict(meta)
    meta.setdefault("arrays", {k: list(getattr(v, "shape", [])) for k, v in arrays.items()})
    (p.with_suffix(".meta.json")).write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return p


def load(path: str | Path) -> Dataset:
    import numpy as np

    p = Path(path)
    if not p.exists():
        raise SystemExit(f"数据文件不存在：{p}（先跑 python -m mathstudio data <project>）")
    with np.load(p) as z:
        arrays = {k: z[k] for k in z.files}
    meta_path = p.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return Dataset(p, arrays, meta)
