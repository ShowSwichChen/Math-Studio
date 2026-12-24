"""旁白：edge-tts 合成 + 词级时间轴（中文必须显式要 WordBoundary）。

除了音频，还产出 timing.json：
    {"fps":30, "beats":{ "b010": {...}}}
其中每个 beat 记录序列归属、时长、词级时间轴、lead_in/tail_out 和来源(align=edge/比例估计)。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from pathlib import Path

from . import cache, lexicon
from .config import Project
from .storyboard import Beat, Storyboard

VOICES = {
    "zh-CN-YunxiNeural": "男声·年轻，最接近科普旁白",
    "zh-CN-YunjianNeural": "男声·沉稳，适合长段证明",
    "zh-CN-YunyangNeural": "男声·播音，字正腔圆",
    "zh-CN-XiaoxiaoNeural": "女声·自然",
    "zh-CN-XiaoyiNeural": "女声·轻快",
}

CHAR_MS = 0.13  # 比例估计：每个汉字的基准时长（秒）


def text_hash(text: str, voice: str, rate: str) -> str:
    return hashlib.sha1(f"{voice}|{rate}|{text}".encode("utf-8")).hexdigest()[:16]


def _synth(text: str, voice: str, rate: str, out: Path) -> tuple[float, list[list]]:
    import edge_tts

    async def run() -> tuple[float, list[list]]:
        comm = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
        words: list[list] = []
        with out.open("wb") as f:
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    f.write(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    s = chunk["offset"] / 1e7
                    e = (chunk["offset"] + chunk["duration"]) / 1e7
                    words.append([chunk["text"], round(s, 3), round(e, 3)])
        return 0.0, words

    _, words = asyncio.run(run())
    from .media import duration

    return duration(out), words


def _with_retry(fn, tries: int = 3, wait: float = 2.0):
    last: Exception | None = None
    for i in range(tries):
        try:
            return fn()
        except Exception as exc:  # 网络抖动/edge 限流
            last = exc
            time.sleep(wait * (i + 1))
    raise last if last else RuntimeError("tts failed")


def synth_beat(project: Project, beat: Beat, voice: str, rate: str, out_dir: Path, force: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    mp3 = out_dir / f"{beat.id}.mp3"
    spoken = lexicon.spoken(beat.text, project)
    key = text_hash(spoken, voice, rate)
    deps = {"text": key, "voice": voice, "rate": rate}
    meta_json = out_dir / f"{beat.id}.words.json"
    if not force and cache.is_fresh(mp3, deps) and meta_json.exists():
        rec = json.loads(meta_json.read_text(encoding="utf-8"))
        rec["cached"] = True
        return rec

    tmp = mp3.with_suffix(".part.mp3")
    dur, words = _with_retry(lambda: _synth(spoken, voice, rate, tmp))
    tmp.replace(mp3)  # 原子替换：半截文件不会留在正式路径上
    if not words:
        words = proportional(spoken, dur)
        align = "proportional"
    else:
        align = "edge"
    rec = {
        "beat": beat.id,
        "sequence": beat.sequence if hasattr(beat, "sequence") else "",
        "duration": round(dur, 3),
        "words": words,
        "align": align,
        "spoken": spoken,
        "voice": voice,
        "rate": rate,
    }
    meta_json.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    cache.mark(mp3, deps, {"duration": rec["duration"], "align": align})
    return rec


PAUSE = {"，": 0.55, "、": 0.45, "：": 0.55, "；": 0.6, "。": 0.9, "！": 0.9, "？": 0.9, "…": 1.0, "—": 0.6}


def proportional(text: str, duration: float) -> list[list]:
    """没有词边界时的退路：按字符等权 + 标点停顿分配时间。"""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return []
    weights = [1.0 + PAUSE.get(c, 0.0) for c in chars]
    total = sum(weights)
    t = 0.0
    out: list[list] = []
    for c, w in zip(chars, weights):
        d = duration * w / total
        out.append([c, round(t, 3), round(t + d, 3)])
        t += d
    return out


def make(project: Project, sb: Storyboard, force: bool = False, only: list[str] | None = None) -> dict:
    project.ensure()
    voice = project.cfg["voice"]
    rate = project.cfg["rate"]
    beats: dict[str, dict] = {}
    local = None
    if project.cfg.get("local_voice"):
        from .local_audio import prepare
        local = prepare(project, sb, force, only)
    old = {}
    if project.timing_file.exists():
        try:
            old = json.loads(project.timing_file.read_text(encoding="utf-8")).get("beats", {})
        except Exception:
            old = {}

    for seq in sb.sequences:
        for beat in seq.beats:
            beat.sequence = seq.id
            if only and beat.id not in only:
                if beat.id in old:
                    beats[beat.id] = old[beat.id]
                    continue
                raise SystemExit(f"--only 指定了 {beat.id}，但它没有可复用的旧结果")
            rec = local[beat.id] if local is not None else synth_beat(project, beat, voice, rate, project.audio, force=force)
            rec["sequence"] = seq.id
            rec["lead_in"] = float(project.cfg["lead_in"])
            rec["tail_out"] = float(project.cfg["tail_out"])
            rec["pause"] = float(getattr(beat, "pause", 0.0) or 0.0)
            rec["text"] = beat.text
            rec["title"] = beat.title
            beats[beat.id] = rec
            flag = "缓存" if rec.get("cached") else "合成"
            print(f"  {beat.id:12s} {rec['duration']:6.2f}s  {rec['align']:12s} {flag}  {beat.title}")
            if local is not None:
                rec.pop("cached", None)

    from . import timeline

    timing = {"fps": project.fps, "title": sb.title, "beats": beats}
    spans = timeline.plan(timing, project.fps)
    timing["spans"] = [
        {
            "beat": s.beat,
            "sequence": beats[s.beat]["sequence"],
            "start_frame": s.start_frame,
            "end_frame": s.end_frame,
            "frames": s.frames,
        }
        for s in spans
    ]
    timing["total_frames"] = timeline.total_frames(spans)
    timing["total_seconds"] = round(timing["total_frames"] / project.fps, 3)
    project.timing_file.write_text(json.dumps(timing, ensure_ascii=False, indent=1), encoding="utf-8")
    return timing
