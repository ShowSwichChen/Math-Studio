"""有理数时间轴：时间只以 Fraction 秒存在，帧号由全局边界量化后相减得到。

原则（MVP 规格 04）：
- 不先经过 float 再转 Fraction；
- 半开区间 [start, end)，先量化全局边界再相减；
- 不同 fps 共用同一张事件意图表，各自投影；
- 两个事件落到同一帧且语义要求先后，必须报冲突，不能静默重排。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from math import floor
from pathlib import Path

FPS_MODES: dict[str, Fraction] = {
    "15": Fraction(15),
    "30": Fraction(30),
    "60": Fraction(60),
    "29.97": Fraction(30000, 1001),
}


def as_time(x) -> Fraction:
    """把 "12/1"、"12.5"、12、12.5 变成精确的 Fraction 秒。"""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        # float 已经是二进制近似值了，只能按最短十进制表示还原
        return Fraction(Decimal(repr(x)))
    s = str(x).strip()
    if not s:
        raise ValueError("空时间")
    if "/" in s:
        return Fraction(s)
    return Fraction(Decimal(s))


def as_fps(x) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, str) and x in FPS_MODES:
        return FPS_MODES[x]
    return as_time(x)


def _nearest_frame(t: Fraction, fps: Fraction) -> int:
    return floor(t * fps + Fraction(1, 2))


def frame_at(t: Fraction, fps: Fraction = Fraction(30)) -> int:
    """全局帧号：半帧进位（四舍五入到最近帧）。"""
    t = as_time(t)
    fps = as_fps(fps)
    if t < 0 or fps <= 0:
        raise ValueError(f"非法时间轴：t={t}, fps={fps}")
    return _nearest_frame(t, fps)


def segment_frames(start: Fraction, end: Fraction, fps: Fraction = Fraction(30)) -> int:
    return frame_at(end, fps) - frame_at(start, fps)


def tstr(t) -> str:
    f = as_time(t)
    return f"{f.numerator}/{f.denominator}"


def tfloat(t) -> float:
    return float(as_time(t))


@dataclass
class BeatSpan:
    beat: str
    start: Fraction
    voice_start: Fraction
    duration: Fraction
    end: Fraction
    fps: Fraction = Fraction(30)
    sequence: str = ""

    @property
    def start_frame(self) -> int:
        return frame_at(self.start, self.fps)

    @property
    def end_frame(self) -> int:
        return frame_at(self.end, self.fps)

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def seconds(self) -> Fraction:
        return self.end - self.start

    def to_json(self) -> dict:
        return {
            "beat": self.beat,
            "start": tstr(self.start),
            "voice_start": tstr(self.voice_start),
            "duration": tstr(self.duration),
            "end": tstr(self.end),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "frames": self.frames,
        }


def plan(timing: dict, fps=Fraction(30)) -> list[BeatSpan]:
    """按 timing.json 的 beats 排时间轴。begin 显式给定时以其为准（首片固定 4×6s）。"""
    fps = as_fps(fps)
    spans: list[BeatSpan] = []
    cursor = Fraction(0)
    raw = timing.get("beats", {})
    records = raw.values() if isinstance(raw, dict) else raw
    for rec in records:
        lead = as_time(rec.get("lead_in", 0))
        tail = as_time(rec.get("tail_out", 0))
        pause = as_time(rec.get("pause", 0))
        dur = as_time(rec.get("duration", 0))
        start = as_time(rec["start"]) if rec.get("start") is not None else cursor
        end = start + lead + dur + tail + pause
        bid = str(rec.get("id") or rec.get("beat"))
        spans.append(BeatSpan(bid, start, start + lead, dur, end, fps,
                             str(rec.get("sequence", ""))))
        cursor = end
    return spans


def total_frames(spans: list[BeatSpan]) -> int:
    return sum(s.frames for s in spans)


def at(spans: list[BeatSpan], beat_id: str, frac=Fraction(1, 2), fps=Fraction(30)) -> int:
    fps = as_fps(fps)
    for s in spans:
        if s.beat == beat_id:
            t = s.start + s.seconds * as_time(frac)
            return frame_at(t, fps)
    raise KeyError(beat_id)


def check_collisions(events: list[dict], fps=Fraction(30)) -> list[str]:
    """同一帧上两个有先后语义的事件 = 冲突。"""
    fps = as_fps(fps)
    by_frame: dict[int, list[dict]] = {}
    for e in events:
        f = frame_at(e.get("target_time", e.get("time", 0)), fps)
        by_frame.setdefault(f, []).append(e)
    out = []
    for f, items in sorted(by_frame.items()):
        if len(items) > 1:
            names = ", ".join(str(i.get("event_id") or i.get("label")) for i in items)
            out.append(f"fps={fps} 第 {f} 帧冲突：{names}")
    return out


def project(events: list[dict], fps=Fraction(30)) -> list[dict]:
    """把事件意图投影到某个 fps：target_time -> expected_frame/quantized_time。"""
    fps = as_fps(fps)
    rows = []
    for e in events:
        t = as_time(e.get("target_time", e.get("time", 0)))
        f = _nearest_frame(t, fps)
        rows.append(
            {
                "event_id": e.get("event_id") or e.get("label"),
                "target_time": tstr(t),
                "fps": tstr(fps),
                "expected_frame": f,
                "quantized_time": tstr(Fraction(f) / fps),
                "anchor_source": e.get("anchor_source", "storyboard"),
                "anchor_uncertainty_ms": e.get("anchor_uncertainty_ms"),
                "note": e.get("note", ""),
            }
        )
    return rows


@dataclass
class EventLedger:
    """记录「计划帧」与「实际帧」。实际帧只能来自渲染时钟或解码画面，不得复制计划值。"""

    path: str | Path | None = None
    fps: Fraction = Fraction(30)
    events: list[dict] = field(default_factory=list)

    def log(self, beat: str, label: str, target_time, source: str = "storyboard", **extra) -> dict:
        # attach_actual 按 label 找第一个未测量的条目；label 重复会把 actual 挂到别的事件上，不许静默。
        if any(e["event_id"] == label for e in self.events):
            raise ValueError(f"事件账本里 label 重复：{label}（每个 mark 用不同的 label）")
        t = as_time(target_time)
        f = _nearest_frame(t, self.fps)
        e = {
            "event_id": label,
            "beat": beat,
            "target_time": tstr(t),
            "fps": tstr(self.fps),
            "expected_frame": f,
            "quantized_time": tstr(Fraction(f) / self.fps),
            "actual_frame": None,
            "actual_evidence": None,
            "anchor_source": source,
            "anchor_uncertainty_ms": extra.get("anchor_uncertainty_ms"),
            "note": extra.get("note", ""),
        }
        self.events.append(e)
        return e

    def attach_actual(self, label: str, actual_frame: int, evidence: str) -> dict | None:
        for e in self.events:
            if e["event_id"] == label and e["actual_frame"] is None:
                e["actual_frame"] = int(actual_frame)
                e["actual_evidence"] = evidence
                e["error_frames"] = int(actual_frame) - int(e["expected_frame"])
                return e
        return None

    def drift(self, tolerance_frames: int = 2) -> list[dict]:
        bad = []
        for e in self.events:
            if e["actual_frame"] is None:
                bad.append({**e, "error_frames": None, "reason": "未测量"})
                continue
            err = int(e["actual_frame"]) - int(e["expected_frame"])
            if abs(err) > tolerance_frames:
                bad.append({**e, "error_frames": err, "reason": f"|{err}|>{tolerance_frames}"})
        return bad

    def to_json(self) -> dict:
        return {
            "fps": tstr(self.fps),
            "tolerance_frames": 2,
            "events": self.events,
            "drift": [
                {"event_id": e["event_id"], "expected_frame": e["expected_frame"],
                 "actual_frame": e["actual_frame"], "error_frames": e.get("error_frames")}
                for e in self.drift()
            ],
        }

    def save(self) -> None:
        if self.path is None:
            return
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.path).write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> "EventLedger":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.events = data.get("events", [])
        self.fps = as_fps(data.get("fps", 30))
        return self


def render_ledger_markdown(events: list[dict], fps=Fraction(30)) -> str:
    rows = ["| event | 计划帧 | 实测帧 | 误差 | 来源 |", "|---|---:|---:|---:|---|"]
    for e in events:
        err = e.get("error_frames")
        rows.append(
            f"| {e['event_id']} | {e['expected_frame']} | {e.get('actual_frame', '未测')} | "
            f"{'—' if err is None else err:+d} | {e.get('anchor_source', '')} |"
        )
    return "\n".join(rows)
