"""Taylor–Green 单序列：一条约 23 秒、一个 Manim Scene、四个 beat。

所有时间都从 timing.json 的旁白词级时间轴取（self.bt("b010").at("正弦")），
不手写秒数；画面时长与计划差超过 2 帧时 finish() 会直接报错。
"""
from __future__ import annotations

import math

import numpy as np

from manim import *  # noqa: F401,F403

from mathstudio.scene import SequenceScene
from mathstudio import visuals


class TaylorGreen(SequenceScene):
    sequence_id = "sq_tg"

    def construct(self) -> None:
        arrays, meta = visuals.load(self.project)
        self.arr = arrays
        self.lim = float(meta["plot"]["vort_lim"])
        self.cmap = meta["plot"]["cmap"]
        self.bg = ManimColor(self.project.palette["bg"])
        self.font = self.project.cfg["font"]
        self.n_frames = arrays["omega"].shape[0] - 1
        self.total = self.seconds_total
        b1, b2, b3, b4 = (self.bt(b) for b in self.seq_beats)
        self.b010, self.b020, self.b030, self.b040 = b1, b2, b3, b4

        self.a_a, self.a_b, self.arrows = ValueTracker(0.0), ValueTracker(0.0), ValueTracker(0.0)
        panel_a = always_redraw(lambda: self._panel(-2.55, self.a_a.get_value(), self.arrows.get_value(), 0))
        panel_b = always_redraw(lambda: self._panel(2.55, self.a_b.get_value(), self.arrows.get_value(), 1))

        tag_a = Text("固定色标 ±1", font=self.font, font_size=20, color=self.c("dim")).move_to([-2.55, 3.25, 0])
        tag_b = Text("每帧归一化", font=self.font, font_size=20, color=self.c("dim")).move_to([2.55, 3.25, 0])
        cb_a = visuals.colorbar(self.lim, self.cmap, 3.0, "", self.font, self.c("dim")).move_to([-2.55, -1.95, 0])
        cb_b = visuals.colorbar(self.lim, self.cmap, 2.4, "", self.font, self.c("dim")).move_to([2.55, -2.15, 0])

        # ---------------- b010：初值 ----------------
        self.add(panel_a, tag_a)
        title = Text("Taylor–Green 涡", font=self.font, font_size=38, color=self.c("fg")).move_to([2.55, 1.55, 0])
        sub = Text("二维 · 无外力 · 周期边界", font=self.font, font_size=22, color=self.c("dim")).move_to([2.55, 0.95, 0])
        self.play(self.a_a.animate.set_value(1.0), run_time=0.7)
        # 每个视觉事件都等旁白念到那个词才发生；账本比对的就是"等得准不准"
        self.play_wait(b1, b1.at("泰勒"))
        self.mark(b1, "field_in", at=b1.at("泰勒"))
        self.play(FadeIn(title), FadeIn(sub), run_time=0.5)
        self.play_wait(b1, b1.at("两个"))
        self.mark(b1, "arrows_in", at=b1.at("两个"))
        self.play(FadeIn(cb_a), self.arrows.animate.set_value(1.0), run_time=0.8)
        self.play_wait(b1, b1.end)

        # ---------------- b020：流函数 → 无散 ----------------
        self.play(FadeOut(title), FadeOut(sub), run_time=0.3)
        psi = MathTex(r"\psi", font_size=64, color=self.c("fg")).move_to([2.55, 1.45, 0])
        inner = MathTex(r"u=\partial_y\psi", font_size=42).move_to([2.55, 0.85, 0])
        inner2 = MathTex(r"v=-\partial_x\psi", font_size=42).move_to([2.55, 0.25, 0])
        div = MathTex(r"\nabla\cdot u=0", font_size=54, color=self.c("c")).move_to([2.55, -0.7, 0])
        self.play_wait(b2, b2.at("流函"))
        self.mark(b2, "psi_in", at=b2.at("流函"))
        self.play(Create(psi), run_time=0.45)
        self.play(Write(inner), Write(inner2), run_time=0.8)
        self.play_wait(b2, b2.at("散度"))
        self.mark(b2, "div_in", at=b2.at("散度"))
        self.play(Write(div), run_time=0.55)
        self.play_wait(b2, b2.end)

        # ---------------- b030：涡量 = 旋度；右侧逐帧归一 ----------------
        self.play(FadeOut(psi), FadeOut(inner), FadeOut(inner2), FadeOut(div), FadeOut(cb_a), run_time=0.4)
        curl = MathTex(r"\omega=\partial_x v-\partial_y u", font_size=36, color=self.c("b")).move_to([-2.55, -2.45, 0])
        self.play_wait(b3, b3.at("涡"))
        self.mark(b3, "curl_in", at=b3.at("涡"))
        self.play(Write(curl), run_time=0.6)
        self.play_wait(b3, b3.at("右边"))
        self.mark(b3, "panel_b_in", at=b3.at("右边"))
        self.add(panel_b, tag_b, cb_b)
        self.play(self.a_b.animate.set_value(1.0), run_time=0.6)
        self.play_wait(b3, b3.at("示意"))
        self.mark(b3, "arrows_out", at=b3.at("示意"))
        self.play(self.arrows.animate.set_value(0.0), run_time=0.8)
        self.play_wait(b3, b3.end)

        # ---------------- b040：能量衰减 ----------------
        # 到这里场已经衰减到 1e-3 量级，固定色标只剩白底：与其看一块白，不如把证据画大。
        self.play(FadeOut(curl), FadeOut(tag_b), FadeOut(cb_b), FadeOut(tag_a),
                  self.a_b.animate.set_value(0.0), self.a_a.animate.set_value(0.0), run_time=0.5)
        axes = visuals.energy_axes(5.6, 3.4, self.c("dim")).move_to([-1.5, 0.85, 0])
        log10 = math.log(10)
        e = np.asarray(self.arr["energy"], dtype=np.float64)
        e = e / e[0]
        dots = VGroup()
        for tt, ee in zip(np.asarray(self.arr["t"], dtype=np.float64)[::12],
                          e[::12]):
            dots.add(Dot(axes.c2p(float(tt), math.log10(max(1e-6, float(ee)))),
                         radius=0.06, color=self.c("c"), fill_opacity=1.0))
        labx = Text("物理时间 t（秒）", font=self.font, font_size=20, color=self.c("dim")).next_to(axes, DOWN, buff=0.22)
        laby = Text("log E/E0", font=self.font, font_size=20, color=self.c("dim")).next_to(axes, LEFT, buff=0.25)
        ttl = Text("数值点 vs 解析解", font=self.font, font_size=24, color=self.c("dim")).next_to(axes, UP, buff=0.2)
        self.play_wait(b4, b4.at("粘性"))
        self.mark(b4, "energy_in", at=b4.at("粘性"))
        self.play(Create(axes), FadeIn(labx), FadeIn(laby), FadeIn(ttl), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.012), run_time=0.9)
        analytic = Line(
            axes.c2p(0, 0), axes.c2p(6, -6 / log10), color=self.c("fg"), stroke_width=2.4
        )
        self.play(Create(analytic), run_time=0.5)
        decay = MathTex(r"E(t)=E_0\,e^{-4\nu t}", font_size=44, color=self.c("fg")).move_to([3.05, 1.15, 0])
        rate = Text("斜率 = −4ν / ln10", font=self.font, font_size=22, color=self.c("b")).next_to(decay, DOWN, buff=0.3)
        self.play_wait(b4, b4.at("四"))
        self.mark(b4, "decay_in", at=b4.at("四"))
        self.play(FadeIn(decay), FadeIn(rate), run_time=0.5)
        self.play_wait(b4, b4.end)
        self.finish()

    # ---- 内部 ----
    def _idx(self) -> int:
        frac = min(1.0, max(0.0, self.now() / self.total))
        return int(round(frac * self.n_frames))

    def _panel(self, x: float, alpha: float, arrows: float, mode: int):
        i = self._idx()
        w = self.arr["omega"][i]
        lim = self.lim if mode == 0 else max(1e-6, float(np.abs(w).max()))
        rgba = visuals.field_rgba(
            w,
            lim,
            self.cmap,
            arrows=(self.arr["u_q"][i], self.arr["v_q"][i]) if arrows > 0.02 else None,
            omega=self.arr["omega"][i],
            arrow_alpha=arrows,
        )
        rf = rgba.astype(np.float32)
        bg = np.array(self.bg.to_rgb(), np.float32) * 255
        rf[..., :3] = bg * (1 - alpha) + rf[..., :3] * alpha
        img = ImageMobject(rf.astype(np.uint8))
        img.width = 4.4
        img.move_to([x, 0.75, 0])
        return img
