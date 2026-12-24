"""SequenceScene：以 Sequence 为增量单元的 Manim 场景。

- 一个 Sequence 一个 mp4，beat 只是它内部的时间锚点（对象身份、相机、颜色跨 beat 不断）。
- 所有等待都走 play_wait(t, until=...)，where until 来自旁白词级时间轴；
  场景结束时若时长与计划差超过 2 帧，直接报错——宁可渲染失败，也不要悄悄错位。
- 事件账本：self.mark(t, label) 记录"这一刻画面该在全局第几帧"，质检拿它和实际帧比对。
"""
from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path

from manim import *  # noqa: F401,F403
from manim.utils.exceptions import EndSceneEarlyException

from .config import Project
from .timeline import EventLedger, as_time, frame_at

HERE = Path(__file__).resolve().parent


class BeatT:
    """一个 beat 的时间视图：.at("词") 给出该词在场景里的绝对秒数。"""

    def __init__(self, rec: dict, span: dict, fps: int, seq_start_frame: int):
        self.rec = rec
        self.id = rec.get("beat") or span["beat"]
        self.sequence = rec.get("sequence", span.get("sequence", ""))
        self.fps = fps
        self.duration = float(rec["duration"])
        self.lead_in = float(rec.get("lead_in", 0.0))
        self.tail_out = float(rec.get("tail_out", 0.0))
        # 分片起点对齐整帧：画面从这一帧开始，旁白从 lead_in 之后开始
        self.t0 = (span["start_frame"] - seq_start_frame) / fps
        self.frames_total = span["frames"]
        self.span_frames = span["frames"]
        self.words = rec.get("words") or []
        self.misses: list[str] = []
        self.full, self._chars = self._build_chars()

    def _build_chars(self):
        chars, full = [], ""
        for w, s, e in self.words:
            w = str(w)
            n = max(1, len(w))
            for i, ch in enumerate(w):
                # 词内时刻 + lead_in；分片内部时间轴从 0 开始
                a = self.lead_in + s + (e - s) * i / n
                b = self.lead_in + s + (e - s) * (i + 1) / n
                chars.append((ch, a, b))
                full += ch
        return full, chars

    def _char_t0(self, ch: str, start: int) -> float | None:
        for i in range(start, len(self._chars)):
            if self._chars[i][0] == ch:
                return float(self._chars[i][1])
        return None

    def at(self, word: str, k: int = 0) -> float:
        """第 k 次（从 0 数）出现的位置，绝对秒。找不到就退到该词首字/段首，并记进 misses。"""
        word = word.replace(" ", "")
        idx, start, found = -1, 0, None
        while True:
            j = self.full.find(word, start)
            if j < 0:
                break
            idx += 1
            if idx == k:
                found = self._char_t0(self.full[j], j)
                break
            start = j + len(word)
        if found is None:
            self.misses.append(word)
            found = self._char_t0(word[0], 0) if word else 0.0
        return self.t0 + (found if found is not None else 0.0)

    def frac(self, f: float) -> float:
        """分片长度的 f 位置（含 lead/tail），绝对秒。"""
        return self.t0 + f * self.frames_total / self.fps

    @property
    def end(self) -> float:
        return self.t0 + self.frames_total / self.fps

    @property
    def end_voice(self) -> float:
        """旁白说完的时刻（不含 tail_out）。"""
        return self.t0 + self.lead_in + self.duration


class _SeqMixin:
    """时间/账本/配色，给 2D 与 3D 两种场景共用。子类在 __init__ 末尾调用 _seq_setup()。"""

    project_dir: Path = Path(".")
    sequence_id: str = ""

    def _seq_setup(self):
        self.project = Project.open(os.environ.get("MATHSTUDIO_PROJECT", str(self.project_dir)))
        self.sequence_id = os.environ.get("MATHSTUDIO_SEQUENCE", self.sequence_id)
        timing = json.loads(self.project.timing_file.read_text(encoding="utf-8"))
        self.timing = timing
        self.fps = int(timing["fps"])
        self.spans = {s["beat"]: s for s in timing["spans"]}
        order = [b for b, s in self.spans.items() if s["sequence"] == self.sequence_id]
        if not order:
            raise RuntimeError(f"timing.json 里没有 sequence {self.sequence_id} 的 beat")
        self.seq_beats = order
        self.seq_start = self.spans[order[0]]["start_frame"]
        self.seq_end = self.spans[order[-1]]["end_frame"]
        self.frames_total = self.seq_end - self.seq_start
        self.seconds_total = self.frames_total / self.fps
        self._beats: dict[str, BeatT] = {}
        self.ledger = EventLedger(self.project.qa / f"events_{self.sequence_id}.json", self.fps)
        self.camera.background_color = self.project.palette["bg"]

    # ---- 时间 ----
    def bt(self, beat_id: str) -> BeatT:
        if beat_id not in self._beats:
            rec = self.timing["beats"][beat_id]
            self._beats[beat_id] = BeatT(rec, self.spans[beat_id], self.fps, self.seq_start)
        return self._beats[beat_id]

    def now(self) -> float:
        return float(self.renderer.time)

    def play(self, *args, subcaption=None, subcaption_duration=None,
             subcaption_offset=0, **kwargs) -> None:
        """正常播放不变；snap 模式下快进旧动画，并停在指定时刻。

        Manim 的 --format=png 会把普通 play 快进到最后状态。若目标落在当前
        动画内部，则用 Manim 自己的 compile/begin/update_to_time 插值到目标，
        再通过 EndSceneEarlyException 走正常的静帧保存路径。每个目标一个进程，
        因而不用把一次动画从中途恢复，也不会输出中间帧或视频。
        """
        target_text = os.environ.get("MATHSTUDIO_SNAP_TIME")
        if target_text is None:
            return super().play(
                *args, subcaption=subcaption, subcaption_duration=subcaption_duration,
                subcaption_offset=subcaption_offset, **kwargs,
            )
        target = float(target_text)
        start = self.now()
        if target < start - 1e-9:
            raise RuntimeError(f"snap 目标 {target:.6f}s 已被越过（当前 {start:.6f}s）")
        if target <= start + 1e-9:
            self.renderer.time = target
            raise EndSceneEarlyException()

        animations = self.compile_animations(*args, **kwargs)
        duration = self.get_run_time(animations)
        if target >= start + duration - 1e-9:
            return super().play(
                *args, subcaption=subcaption, subcaption_duration=subcaption_duration,
                subcaption_offset=subcaption_offset, **kwargs,
            )

        self.compile_animation_data(*args, **kwargs)
        self.begin_animations()
        self.update_to_time(target - start)
        self.renderer.time = target
        raise EndSceneEarlyException()

    def mark(self, beat: BeatT, label: str, frac: float | None = None,
             at: float | None = None) -> None:
        """记一笔事件：这一刻**画面上的事件开始发生**（物体开始出现，不是已经出现）。

        - at 给绝对秒（一般来自 beat.at("词")）；否则 frac 给 beat 内比例；都没有就用旁白起点。
        - actual 来自渲染时钟，但时钟刚被 play_wait 拨到锚点上，所以账本的 expected/actual
          之差只能抓到「前面的动画拖过了锚点」。真正独立的证据是 qa Q-A5 解码成片做的像素差分：
          锚点前后画面必须变了。因此 mark 要紧挨着它描述的 self.play() 之前。
        - label 全段唯一（重复会直接报错，否则 actual 会挂到别的事件上）。
        """
        if at is not None:
            planned = float(at)
        else:
            planned = beat.t0 + beat.lead_in + (beat.duration * (frac or 0.0))
        # beat.t0 / now() 都是 Sequence 本地时间；账本要全片时间，统一加 seq_start
        start = Fraction(self.seq_start, self.fps)
        expected = frame_at(as_time(planned) + start, self.fps)
        actual = frame_at(as_time(self.now()) + start, self.fps)
        self.ledger.log(beat.id, label, Fraction(expected, self.fps), source="scene")
        self.ledger.attach_actual(label, actual, "scene.mark():renderer.time + seq_start")
        self._last_mark = (label, float(self.now()))

    def sync(self, target: float) -> float:
        """等到绝对时刻 target（宽松版 play_wait：已经过去就什么也不做）。

        连写多个 play_wait 时，前一段动画的尾巴常常吃掉 1-2 帧；宽松版把"稍微晚了"
        当成正常，真正的时长偏差仍由 finish() 在段尾一次性把关。
        """
        dt = float(target) - self.now()
        if dt < -0.12 and os.environ.get("MATHSTUDIO_DEBUG_SYNC"):
            lm = getattr(self, "_last_mark", None)
            print(f"[sync-late] now={self.now():.3f} target={float(target):.3f} "
                  f"late={-dt:.3f}s after={lm}", flush=True)
        if dt > 0.02:
            self.wait(dt)
        return dt

    def play_wait(self, t: BeatT, until: float | None = None, intro: float = 0.25) -> float:
        """等到 until（默认这一段结束）。返回这一段的秒数。"""
        until = t.end if until is None else float(until)
        dt = until - self.now()
        # 动画本身有帧量化误差（通常 1–2 帧）：小于 4 帧的超时记为"稍微晚了"，
        # 由事件账本如实记录；只有真正错过锚点（> 4 帧或 0.2s）才立刻报错。
        late_tol = max(0.2, 4.0 / self.fps)
        if dt < -late_tol:
            raise RuntimeError(
                f"beat {t.id} 的等待已经超时 {-dt:.3f}s（now={self.now():.3f}s, until={until:.3f}s）"
                f"——at() 锚点落在上一段动画之后，检查 play_wait 的 until 或锚点词"
            )
        if dt < -(1.5 / self.fps):
            self.overshoots = getattr(self, "overshoots", [])
            self.overshoots.append({"beat": t.id, "late_s": round(-dt, 3)})
        if dt > 0.02:
            self.wait(dt)
        return dt

    def fit(self, target: float, want: float = 1.2, floor: float = 0.22) -> float:
        """把这段动画的终点钉在 target 秒之前（永不越过锚点）。

        用法固定为：play_wait(b, 本段锚点) → play(..., run_time=self.fit(下一个锚点))。
        动画时长短于空档时由随后的 play_wait 补足，因此误差不会累积。
        """
        span = float(target) - self.now()
        return float(min(want, max(floor, span - 2.0 / self.fps)))

    def finish(self) -> None:
        gap = self.seconds_total - self.now()
        if gap > 0:
            self.wait(gap)
        off = self.now() - self.seconds_total
        # 默认 2 帧；迁移项目（旧逐 beat 场景搬进连续 Sequence）用 studio.yaml 的
        # beat_tolerance_s 放宽一拍：越界量由 tools/replan_tails.py 写回 timing.json 的
        # tail_out 逐轮收敛，收敛后把阈值调回 2 帧即可。
        tol = float(self.project.cfg.get("beat_tolerance_s", 0) or (2.0 / self.fps))
        if abs(off) > tol:
            raise RuntimeError(
                f"场景时长 {self.now():.3f}s 与计划 {self.seconds_total:.3f}s 相差 {off:+.3f}s"
                f"（超过 {tol * self.fps:.1f} 帧的容差 beat_tolerance_s={tol}），请检查 play_wait 的 until"
            )
        # snap 只是视觉调试，不得覆盖正式渲染产生的事件账本与 QA 记录。
        if os.environ.get("MATHSTUDIO_SNAP"):
            return
        self.ledger.save()

        def write_qa(name: str, payload) -> None:
            out = self.project.qa / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

        # 无条件写：只在「有内容」时才写的话，上一轮的旧文件会留下来，
        # QA 会一直报已经修好的未命中/超时（本项目踩过：文件停在上一轮 10:39）。
        write_qa(f"seconds_late_{self.sequence_id}.json",
                 getattr(self, "overshoots", None) or {})
        misses = {b.id: b.misses for b in self._beats.values() if b.misses}
        write_qa(f"anchor_misses_{self.sequence_id}.json", misses)

    # ---- 视觉小工具 ----
    def c(self, semantic: str):
        """语义颜色：velocity/vorticity/… → 颜色。跨 beat 用同一个名字。"""
        return ManimColor(self.project.color(semantic))

    def sweep(self, keep=(), run_time: float = 0.5) -> None:
        """淡出这一拍临时放上去的东西，只留纸、标题和 keep 点名的对象。

        镜头切换时用它，比手写一长串 VGroup(...) 稳：漏一个标签就会在下一拍
        里跟新内容叠在一起。
        """
        paper = getattr(self, "_paper", None)
        title = getattr(self, "_title", None)
        keep_set = list(keep) + [m for m in (paper, title) if m is not None]
        kill = [m for m in self.mobjects if m not in keep_set]
        if kill:
            self.play(*[FadeOut(m) for m in kill], run_time=run_time)

    def top(self, text: str, color=None, size: int = 34, run_time: float = 0.35):
        """段落标题：顶部安全区，换标题时旧标题淡出、新标题淡入。"""
        from . import sketch as _K

        color = color or self.project.cfg["palette"]["fg"]
        buff = getattr(self, "top_buff", 0.40)
        new = _K.hand_text(text, size=size, color=color).to_edge(UP, buff=buff)
        old = getattr(self, "_title", None)
        self._title = new
        if old is None:
            self.play(FadeIn(new, shift=DOWN * 0.12), run_time=run_time)
        else:
            self.play(FadeOut(old, shift=UP * 0.08), FadeIn(new, shift=DOWN * 0.08),
                      run_time=run_time)
        return new

    def label(self, text: str, **kw):
        """场景内中文标签（顶部安全区，不与底部字幕打架）。"""
        return Text(text, font=self.project.cfg["font"], **kw).to_edge(UP, buff=0.45)

    @staticmethod
    def timeline_dot(curve, f, color=None, radius=0.09):
        """沿折线/曲线走的点：f ∈ [0,1]。"""
        from manim.utils.bezier import interpolate

        pts = curve.points
        if len(pts) < 3:
            return Dot(curve.get_start(), radius=radius, color=color)
        pts = pts[::2] if len(pts) % 2 == 0 else pts
        n = len(pts) - 1
        pos = max(0.0, min(1.0, f)) * n
        i = min(n - 1, int(pos))
        p = interpolate(pts[i], pts[i + 1], pos - i)
        return Dot(p, radius=radius, color=color)


class SequenceScene(_SeqMixin, Scene):
    """2D 连续场景：子类实现 construct()，用 self.bt("b010") 拿时间。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._seq_setup()


class Seq3DScene(_SeqMixin, ThreeDScene, Scene):
    """三维连续场景：默认正交相机 + 固定朝向，子类用 self.orbit(theta) 转视角。"""

    def __init__(self, phi: float = 65.0, theta: float = -55.0, zoom: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self._seq_setup()
        self.set_camera_orientation(phi=phi * DEGREES, theta=theta * DEGREES, zoom=zoom)

    def orbit(self, theta_to: float, run_time: float = 4.0, phi_to: float | None = None):
        """绕 z 轴转到 theta_to（度）；用于给三维结构一个可读的视差。"""
        kw = {"theta": theta_to * DEGREES}
        if phi_to is not None:
            kw["phi"] = phi_to * DEGREES
        self.move_camera(**kw, run_time=run_time)
