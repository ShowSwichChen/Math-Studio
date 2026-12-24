"""开场：手绘体提问卡（HTML 渲染的静帧，慢推到下一个镜头）。

这张卡是 BB-Video 那一类插图/手绘能力的入口：素材由 HTML/SVG 生成，
数学内容与旁白仍由 storyboard / claims 管。
"""
from __future__ import annotations

from manim import *

from mathstudio.scene import SequenceScene
from mathstudio.illustrate import still


class Hook(SequenceScene):
    sequence_id = "sq_hook"

    def construct(self):
        p = self.project
        b = self.bt("b005")
        card = ImageMobject(str(still(p, "hook"))).scale_to_fit_height(8.0)
        self.add(card)
        card.set_opacity(0)
        self.play(card.animate.set_opacity(1).scale(1.02), run_time=1.0)
        self.play_wait(b, b.at("涡"))
        self.mark(b, "hook_in", at=b.at("涡"))
        self.play(card.animate.scale(1.06), run_time=max(0.8, float(b.end) - 1.0 - self.now()))
        self.finish()

