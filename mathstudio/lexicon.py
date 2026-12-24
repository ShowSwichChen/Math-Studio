"""说出来的读音。喂给 TTS 的文本用它替换，屏幕上仍然显示原文。

    lexicon.json（项目内）优先，其次 DEFAULTS。
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULTS = {
    "λ": "兰姆达",
    "Δ": "拉普拉斯算子",
    "∇": "梯度",
    "∫": "积分",
    "∑": "求和",
    "∂": "偏导",
    "ℝ": "实数集",
    "ℂ": "复数集",
    "π₁": "基本群",
    "S³": "三维球面",
    "S²": "二维球面",
    "Ric": "里奇",
    "Re": "实部",
    "Im": "虚部",
    "T²": "环面",
    "‖": "范数",
    "ω": "涡量",
    "ν": "粘性系数",
}


def load(project_dir: str | Path | None = None) -> dict[str, str]:
    table = dict(DEFAULTS)
    if project_dir:
        f = Path(project_dir) / "lexicon.json"
        if f.exists():
            try:
                table.update({str(k): str(v) for k, v in json.loads(f.read_text(encoding="utf-8")).items()})
            except Exception:
                pass
    return table


def spoken(text: str, project=None) -> str:
    table = load(project.dir if project is not None else None)
    for k in sorted(table, key=len, reverse=True):
        text = text.replace(k, table[k])
    return text
