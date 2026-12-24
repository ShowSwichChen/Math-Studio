"""体渲染数据：把 tg3d 的 |ω| 预渲染成一组 MIP 帧（相机绕 z 轴转）。

- 帧数固定 96、尺寸 420：够 10 秒左右的缓慢旋转，也够 1080p 播（放大后略软，可接受）。
- 预计算放在 `mathstudio data`，Manim 渲染时只读 npz，不阻塞场景。
- 内容哈希缓存（cached_render）；写 `build/data/volume.meta.json` 声明 inputs / outputs / params，
  render 据此判断分片是否还新鲜。
"""
from __future__ import annotations

from ..config import Project
from . import ensure_source, finish_precomputed

PARAMS = {
    "frames": 96,
    "size": 420,
    "steps": 84,
    "theta": [-50.0, 12.0],   # JSON 稳定：用 list，不用 tuple
    "phi": 62.0,
    "vmax": 2.0,
}
SOURCE = "build/data/tg3d.npz"


def build(project: Project) -> dict:
    src = ensure_source(project)
    from .. import volume

    return finish_precomputed(
        project, "volume", SOURCE, PARAMS,
        "MIP 是投影示意，不是数值验证对象；来源数据是 tg3d.npz（解析初值，无时间推进）",
        src, volume, volume.build_series,
    )
