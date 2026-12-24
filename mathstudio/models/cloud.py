"""三维点云的烘焙序列（见 mathstudio/cloud.py）。

- 预计算放在 `mathstudio data`，场景只读 `build/cloud/tg3d.npz`。
- 内容哈希缓存（cached_render）；写 `build/data/cloud.meta.json` 声明依赖。
- 在 storyboard 里这样声明：`model: tg3d, cloud`——场景既读原始数据也读这份烘焙序列。
"""
from __future__ import annotations

from ..config import Project
from . import ensure_source, finish_precomputed

PARAMS = {
    "frames": 96,
    "size": 720,
    "theta": [-55.0, 15.0],
    "phi": 68.0,
    "scale": 1.0,
}
SOURCE = "build/data/tg3d.npz"


def build(project: Project) -> dict:
    src = ensure_source(project)
    from .. import cloud

    return finish_precomputed(
        project, "cloud", SOURCE, PARAMS,
        "涡线点云是初值结构的示意，不是数值验证对象；来源数据是 tg3d.npz",
        src, cloud, cloud.render_frames,
    )
