"""三维 Taylor–Green 初值：涡线的旋转烘焙帧，按渲染时钟逐帧取用。

数据由 `mathstudio data --sequence sq_tg3d` 预计算（models/cloud.py）。
这是 V1（解析初值的示意），不是三维湍流的演化。
"""
from __future__ import annotations

import numpy as np
from manim import *

from mathstudio.scene import SequenceScene


class TG3D(SequenceScene):
    sequence_id = "sq_tg3d"

    def construct(self):
        p, font = self.project, self.project.cfg["font"]
        frames = np.load(p.build / "cloud" / "tg3d.npz")["frames"]
        n = int(frames.shape[0])
        dur = float(self.seconds_total)

        b1, b2 = self.bt("b050"), self.bt("b060")
        t0 = self.now()

        imgs = Group(*[ImageMobject(frames[i]).scale_to_fit_height(5.2).move_to([0.6, 0.0, 0])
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

        title = Text("三维 Taylor–Green 初值", font=font, font_size=30, color=self.c("fg"))
        sub = Text("线 = 涡线（沿 ω 积分）· 位置 = |ω| 采样", font=font, font_size=20, color=self.c("dim"))
        title.to_corner(UL, buff=0.7)
        sub.next_to(title, DOWN, buff=0.14).align_to(title, LEFT)
        self.play_wait(b1, b1.at("三维"))
        self.mark(b1, "cloud_in", at=b1.at("三维"))
        self.play(FadeIn(title), FadeIn(sub), run_time=0.5)

        note = Text("只有一个瞬间的初值：没有时间推进", font=font, font_size=20, color=self.c("b"))
        note.next_to(sub, DOWN, buff=0.45).align_to(sub, LEFT)
        self.play_wait(b2, b2.at("这些点"))
        self.mark(b2, "note_in", at=b2.at("这些点"))
        self.play(FadeIn(note), run_time=0.35)
        self.play_wait(b2, b2.end)
        self.finish()
