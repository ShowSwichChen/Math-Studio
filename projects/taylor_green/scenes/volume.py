"""体渲染：MIP 帧序列（相机角度已烘进帧里），按渲染时钟逐帧取用。

帧来自 `mathstudio data --sequence sq_vol`（models/volume.py 预计算）。
全部帧一次性载入、用 updater 按 self.now() 选帧——不用逐帧 wait，
否则 Manim 的帧量化会把每段的等待向上取整，几秒就漂出去。
"""
from __future__ import annotations

import numpy as np
from manim import *

from mathstudio.scene import SequenceScene


class Volume(SequenceScene):
    sequence_id = "sq_vol"

    def construct(self):
        p, font = self.project, self.project.cfg["font"]
        grid = np.load(p.build / "volume" / "tg3d.npz")["frames"]
        n = int(grid.shape[0])
        dur = float(self.seconds_total)

        b1, b2 = self.bt("b070"), self.bt("b080")
        t0 = self.now()

        imgs = Group(*[ImageMobject(grid[i]).scale_to_fit_height(5.0).move_to([0.75, -0.15, 0])
                        for i in range(n)])
        for im in imgs:
            im.set_opacity(0)
        self.add(imgs)
        imgs[0].set_opacity(1)

        def pick(_m):
            idx = min(n - 1, max(0, int((self.now() - t0) / max(1e-6, dur / n))))
            for j, im in enumerate(imgs):
                im.set_opacity(1.0 if j == idx else 0.0)

        imgs.add_updater(pick)

        title = Text("MIP：每条视线取最大值", font=font, font_size=30, color=self.c("fg")).to_corner(UL, buff=0.7)
        self.play_wait(b1, b1.at("MIP"))
        self.mark(b1, "mip_in", at=b1.at("MIP"))
        self.play(FadeIn(title), run_time=0.45)

        flat = Text("深度被压平：只能看结构，不能量距离", font=font, font_size=20, color=self.c("b"))
        flat.next_to(title, DOWN, buff=0.16).align_to(title, LEFT).set_max_width(5.4)
        self.play_wait(b2, b2.at("深度"))
        self.mark(b2, "flat_in", at=b2.at("深度"))
        self.play(FadeIn(flat), run_time=0.35)
        self.play_wait(b2, b2.end)
        self.finish()
