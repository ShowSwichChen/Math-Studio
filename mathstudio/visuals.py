"""模型 → 数据 → 视图：把数值场变成 Manim 可显示的元素。

设计取舍：
- 场用 ImageMobject（每帧重造），箭头也画进同一张 RGBA 里（PIL），
  这样每帧只依赖 numpy/PIL，不产生上千个 Mobject，渲染时间可控。
- 色标是独立 VGroup：左图固定 ±lim，右图逐帧归一化，两侧用同一份数据。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from manim import (
    VGroup,
    Rectangle,
    Text,
    Line,
    Dot,
    ImageMobject,
    DashedVMobject,
    Axes,
    RIGHT,
    LEFT,
    DOWN,
    UP,
)
from PIL import Image as PILImage, ImageDraw

PANEL = 640  # 内部像素尺寸（显示时缩放到 width）


def load(project) -> tuple[dict, dict]:
    import json

    npz = project.data / "tg.npz"
    meta = json.loads((project.data / "tg.meta.json").read_text(encoding="utf-8"))
    with np.load(npz) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, meta


def _lut(cmap: str = "RdBu_r") -> np.ndarray:
    from matplotlib import colormaps

    return (colormaps[cmap](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def field_rgba(
    values: np.ndarray,
    lim: float,
    cmap: str = "RdBu_r",
    size: int = PANEL,
    arrows: tuple[np.ndarray, np.ndarray] | None = None,
    omega: np.ndarray | None = None,
    arrow_alpha: float = 1.0,
    arrow_scale: float = 0.55,
) -> np.ndarray:
    """把一个标量场画成 RGBA；可选把速度箭头画进同一张图。"""
    lut = _lut(cmap)
    norm = np.clip((np.asarray(values, np.float32) + lim) / (2 * lim), 0, 1)
    idx = (norm * 255).astype(np.uint8)
    rgb = lut[idx]
    img = PILImage.fromarray(rgb).resize((size, size), PILImage.BICUBIC)
    if arrows is not None and arrow_alpha > 0:
        u, v = arrows
        n = u.shape[0]
        step = size / n
        draw = ImageDraw.Draw(img, "RGBA")
        umax = max(1e-9, float(np.abs(u).max()), float(np.abs(v).max()))
        # 箭头太密会糊成一片：超过 18×18 就抽稀
        stride = max(1, int(np.ceil(n / 16.0)))
        cell = step * stride
        lw = max(2, size // 200)
        for j in range(0, n, stride):
            for i in range(0, n, stride):
                cx, cy = (i + 0.5) * step, (j + 0.5) * step
                dx = float(u[j, i]) / umax * arrow_scale * cell
                dy = -float(v[j, i]) / umax * arrow_scale * cell
                if abs(dx) + abs(dy) < 0.10 * cell:
                    continue
                warm = omega is not None and float(omega[j, i]) >= 0
                a = int(255 * arrow_alpha)
                color = (255, 232, 150, a) if warm else (190, 226, 255, a)
                outline = (10, 12, 16, a)
                sx, sy = cx - dx * 0.45, cy - dy * 0.45
                ex, ey = cx + dx * 0.55, cy + dy * 0.55
                draw.line([(sx, sy), (ex, ey)], fill=outline, width=lw + 2)
                draw.line([(sx, sy), (ex, ey)], fill=color, width=lw)
                k = 0.42
                head = [
                    (ex, ey),
                    (ex - dx * k - dy * k * 0.6, ey - dy * k + dx * k * 0.6),
                    (ex - dx * k + dy * k * 0.6, ey - dy * k - dx * k * 0.6),
                ]
                draw.polygon(head, fill=outline)
                inner = [
                    (ex - dx * 0.06, ey - dy * 0.06),
                    (ex - dx * (k - 0.06) - dy * (k - 0.06) * 0.6, ey - dy * (k - 0.06) + dx * (k - 0.06) * 0.6),
                    (ex - dx * (k - 0.06) + dy * (k - 0.06) * 0.6, ey - dy * (k - 0.06) - dx * (k - 0.06) * 0.6),
                ]
                draw.polygon(inner, fill=color)
    rgba = np.zeros((size, size, 4), np.uint8)
    rgba[..., :3] = np.array(img)
    rgba[..., 3] = 255
    return rgba


def panel(values, lim, width=4.5, **kw) -> ImageMobject:
    img = ImageMobject(field_rgba(values, lim, **kw))
    img.width = width
    return img


def colorbar(lim: float, cmap: str, width: float, label: str, font: str, color) -> VGroup:
    """横向色标条：−lim … +lim，带标题。"""
    from matplotlib import colormaps

    n = 64
    blocks = VGroup()
    for i in range(n):
        from matplotlib.colors import to_hex

        c = to_hex(colormaps[cmap](i / (n - 1)))
        r = Rectangle(width=width / n, height=0.16, stroke_width=0, fill_color=c, fill_opacity=1)
        blocks.add(r)
    blocks.arrange(RIGHT, buff=0)
    lo = Text(f"−{lim:g}", font=font, font_size=18, color=color)
    hi = Text(f"+{lim:g}", font=font, font_size=18, color=color)
    lo.next_to(blocks, LEFT, buff=0.12)
    hi.next_to(blocks, RIGHT, buff=0.12)
    cap = Text(label, font=font, font_size=18, color=color)
    cap.next_to(blocks, DOWN, buff=0.08)
    return VGroup(blocks, lo, hi, cap)


def energy_axes(width: float, height: float, color) -> Axes:
    axes = Axes(
        x_range=[0, 6, 1],
        y_range=[-3, 0, 1],
        x_length=width,
        y_length=height,
        tips=False,
        axis_config={"color": color, "stroke_width": 2, "include_numbers": False},
    )
    return axes
