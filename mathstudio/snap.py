"""单帧直出：直接从 Manim 场景写 PNG，不经过分片、音视频合成或 FFmpeg 抽帧。

时间均为 Sequence 本地秒；事件使用账本里的全片 expected_frame，再换算成本地时间。
每个目标单独启动一次 Manim，避免中途恢复动画造成状态污染。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from . import render, toolchain
from .config import Project
from .timeline import as_time, frame_at, plan


def _csv(value: str | None) -> list[str]:
    return [x.strip() for x in (value or "").split(",") if x.strip()]


def _spans(project: Project, sequence: str) -> list:
    rows = [s for s in plan(project.timing(), project.fps) if s.sequence == sequence]
    if not rows:
        raise ValueError(f"timing.json 里没有 sequence {sequence} 的 beat")
    return rows


def resolve_targets(project: Project, sequence: str, times: str | None = None,
                    events: str | None = None) -> list[dict]:
    """把 --times / --events 转成稳定的输出名和 Sequence 本地秒。"""
    spans = _spans(project, sequence)
    duration = sum(s.frames for s in spans) / project.fps
    seq_start = spans[0].start_frame
    targets: list[dict] = []

    for text in _csv(times):
        seconds = float(text)
        if seconds < 0 or seconds > duration + 1e-9:
            raise ValueError(f"时刻 {seconds:g}s 超出 {sequence} 的范围 [0, {duration:.6f}]s")
        seconds = min(seconds, duration)
        frame = frame_at(as_time(seconds), project.fps)
        targets.append({"name": f"t{seconds:07.3f}_f{frame:05d}", "seconds": seconds})

    event_ids = _csv(events)
    if event_ids:
        path = project.qa / f"events_{sequence}.json"
        if not path.exists():
            raise ValueError(f"没有事件账本：{path}；请先 render 一次，或改用 --times")
        records = json.loads(path.read_text(encoding="utf-8")).get("events", [])
        by_id = {str(e.get("event_id")): e for e in records}
        missing = [name for name in event_ids if name not in by_id]
        if missing:
            raise ValueError(f"账本里没有事件 {missing}；可选：{sorted(by_id)}")
        for name in event_ids:
            event = by_id[name]
            global_frame = int(event["expected_frame"])
            seconds = (global_frame - seq_start) / project.fps
            if seconds < 0 or seconds > duration + 1e-9:
                raise ValueError(f"事件 {name} 的帧号 {global_frame} 不在 {sequence} 内")
            targets.append({"name": f"event_{name}_f{global_frame:05d}",
                            "seconds": min(seconds, duration)})

    # 不给时刻/事件就是 Manim 原生末帧 PNG；同一输出名只渲染一次。
    unique = {t["name"]: t for t in targets}
    return list(unique.values()) or [{"name": "last", "seconds": None}]


def _run_one(project: Project, sequence: str, preset: str, target: dict) -> Path:
    scene_file, cls = render.discover_scene(project, sequence)
    quality, res, _ = render.PRESETS[preset]
    name = target["name"]
    out = project.build / "snaps" / sequence / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    media = project.build / "snaps" / ".media" / sequence

    env = toolchain.env()
    env["MATHSTUDIO_PROJECT"] = str(project.dir.resolve())
    env["MATHSTUDIO_SEQUENCE"] = sequence
    env["MATHSTUDIO_SNAP"] = "1"
    seconds = target["seconds"]
    spans = _spans(project, sequence)
    duration = sum(s.frames for s in spans) / project.fps
    if seconds is not None and seconds < duration - 1e-9:
        env["MATHSTUDIO_SNAP_TIME"] = repr(seconds)
    env["PYTHONPATH"] = str(toolchain.ROOT) + (
        (";" + env["PYTHONPATH"]) if env.get("PYTHONPATH") else ""
    )
    cmd = [
        toolchain.python(), "-m", "manim", "--format", "png",
        quality, "--fps", str(project.fps), "-r", res,
        "--media_dir", str(media), "-o", name, "--progress_bar", "none",
        str(scene_file), cls,
    ]
    # 防止 Manim 异常退出但旧文件尚在时误收旧图。
    for old in (media / "images").rglob(f"{name}.png") if (media / "images").exists() else []:
        old.unlink()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, cwd=str(toolchain.ROOT),
                          timeout=int(project.cfg.get("render_timeout", 3600)))
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-25:])
        raise RuntimeError(f"manim 单帧渲染失败：\n{tail}")
    found = list((media / "images").rglob(f"{name}.png"))
    if not found:
        raise FileNotFoundError(f"manim 没产出 {name}.png（media_dir={media}）")
    shutil.copy2(found[0], out)
    return out


def make(project: Project, sequence: str, times: str | None = None,
         events: str | None = None, preset: str = "sketch") -> list[dict]:
    """直接输出 PNG；返回带路径、预设和本地时刻的清单。"""
    rows = []
    for target in resolve_targets(project, sequence, times, events):
        out = _run_one(project, sequence, preset, target)
        rows.append({"sequence": sequence, "preset": preset,
                     "seconds": target["seconds"], "output": str(out)})
    return rows
