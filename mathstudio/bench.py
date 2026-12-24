"""渲染吞吐基准：在这台机器上实测每种 preset 的帧率，用来给 ETA 和并行数决策。

为什么需要它：Manim 的耗时几乎全在 Python 光栅化与对象构建上，跨机器、
跨场景差别极大（矢量图 vs 体渲染图，能差 5–10 倍）。写死常量只会骗人，
所以这里用一段合成场景实测，结果落到 build/bench/render_fps.json。

用法：
    python -m mathstudio bench projects/taylor_green
    python -m mathstudio bench projects/taylor_green --presets preview,production
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from . import cache, toolchain
from .config import Project

# 合成场景：n 个 0.2 s 的小动画（默认 30 个 = 6 s / 180 帧），覆盖 Text 构建、
# Write 光栅化、背景与编码。测两遍（n=1 / n=30）扣掉进程启动与 TeX/字体初始化的
# 固定开销，得到的才是"每帧"成本。
SYNTH = '''import os
from manim import *


class Bench(Scene):
    def construct(self):
        n = int(os.environ.get("MANIM_BENCH_N", "30"))
        for i in range(n):
            t = Text(f"bench {i}", font="Microsoft YaHei", font_size=60)
            t.scale(0.8)
            self.play(Write(t), run_time=0.2)
            if i < n - 1:
                self.play(FadeOut(t, run_time=0.01))
'''

QUALITY = {
    "sketch": ("-ql", "960,540"),
    "draft": ("-qm", "960,540"),
    "preview": ("-qh", "1280,720"),
    "production": ("-qh", "1920,1080"),
    "master": ("-qk", "3840,2160"),
}

# 没测过时的保守兜底（fps）：宁可乐观也不要给一个乐观到失真的数。
FALLBACK_FPS = {
    "sketch": 120.0,
    "draft": 100.0,
    "preview": 44.0,
    "production": 33.0,
    "master": 8.0,
}


def _bench_dir(project: Project) -> Path:
    d = project.build / "bench"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _results_path(project: Project) -> Path:
    return _bench_dir(project) / "render_fps.json"


def measure(project: Project, presets: list[str] | None = None,
            force: bool = False) -> dict:
    """实测各 preset 的渲染帧率并落盘。返回 {preset: {fps, frames, seconds}}。"""
    presets = presets or ["preview", "production"]
    path = _results_path(project)
    known: dict = {}
    if path.exists():
        try:
            known = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            known = {}

    scene = _bench_dir(project) / "bench_scene.py"
    deps = {"src": cache.digest(SYNTH), "py": toolchain.python()}
    if force or not scene.exists() or not cache.is_fresh(scene, deps):
        scene.write_text(SYNTH, encoding="utf-8")
        cache.mark(scene, deps)

    def _one(preset: str, n: int) -> tuple[int, float]:
        quality, res = QUALITY[preset]
        media = _bench_dir(project) / f"media_{preset}_{n}"
        env = {k: str(v) for k, v in toolchain.env().items()}
        env["PYTHONPATH"] = str(toolchain.ROOT)
        env["MANIM_BENCH_N"] = str(n)
        cmd = [
            toolchain.python(), "-m", "manim", quality, "--fps", "30", "-r", res,
            "--media_dir", str(media), "-o", f"bench_{preset}_{n}",
            str(scene), "Bench",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
        secs = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError("基准渲染失败：\n" + (proc.stderr or proc.stdout)[-800:])
        videos = list((media / "videos").rglob(f"bench_{preset}_{n}.mp4"))
        if not videos:
            raise RuntimeError(f"基准场景没产出视频（preset={preset}, media={media}）")
        return _frames(videos[0]), secs

    out = dict(known)
    for preset in presets:
        if preset not in QUALITY:
            raise ValueError(f"未知 preset：{preset}（可选 {', '.join(QUALITY)}）")
        f1, t1 = _one(preset, 1)
        f2, t2 = _one(preset, 30)
        startup = max(0.0, t1)
        frames = max(1, f2 - f1)
        secs = max(0.1, t2 - startup)
        fps = frames / secs
        out[preset] = {"fps": round(fps, 1), "frames": frames, "seconds": round(secs, 2),
                       "startup_s": round(startup, 2)}
        print(f"· {preset:10s} {frames:5d} 帧 / {secs:6.2f} s  →  {fps:6.1f} fps"
              f"（启动 {startup:.1f} s，已扣除）")

    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _frames(path: Path) -> int:
    from .media import nframes

    return nframes(path)


def fps_for(project: Project, preset: str) -> tuple[float, bool]:
    """返回 (fps, 是否实测)。没测过就用兜底并标记，让调用方在输出里说清楚。"""
    path = _results_path(project)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if preset in data and data[preset].get("fps"):
                return float(data[preset]["fps"]), True
        except Exception:  # noqa: BLE001
            pass
    return FALLBACK_FPS.get(preset, 50.0), False


def plan(project: Project, preset: str = "production") -> dict:
    """按 Sequence 汇总计划帧数，给出估算耗时与建议并发数。"""
    timing = project.timing()
    spans = list(timing.get("spans", []))
    order = [s.id for s in project.board.sequences]
    frames: dict[str, int] = {sid: 0 for sid in order}
    for s in spans:
        sid = s.get("sequence")
        if sid in frames:
            frames[sid] += int(s.get("frames", 0))
    fps, measured = fps_for(project, preset)
    total = sum(frames.values())
    cores = os.cpu_count() or 4
    # Manim 单进程主要吃 1.5–2 核；再高会互相抢内存带宽（实测 8 段并行只比 4 段快 5%）
    suggested = max(1, min(len(order), 4, max(2, cores // 4)))
    eta1 = total / fps if fps else 0.0
    etaN = eta1 / min(suggested, max(1, len(order))) * 1.15  # 并行效率约 87%
    return {
        "preset": preset, "fps": fps, "measured": measured, "cores": cores,
        "frames": frames, "total_frames": total, "suggested_jobs": suggested,
        "eta_serial_s": round(eta1, 1), "eta_parallel_s": round(etaN, 1),
    }


def report(project: Project, preset: str = "production") -> str:
    p = plan(project, preset)
    lines = []
    src = "实测" if p["measured"] else "兜底估值（先跑 `mathstudio bench` 实测）"
    lines.append(f"· 渲染计划  [{p['preset']}]  {p['fps']:.1f} fps（{src}），"
                 f"{p['total_frames']} 帧 / {p['cores']} 核")
    for sid, n in p["frames"].items():
        if n:
            lines.append(f"    {sid:14s} {n:6d} 帧  ≈ {n / p['fps'] / 60:5.1f} min（单进程）")
    lines.append(f"    合计 串行 ≈ {p['eta_serial_s'] / 60:.1f} min · "
                 f"{p['suggested_jobs']} 路并行 ≈ {p['eta_parallel_s'] / 60:.1f} min"
                 f"（建议 --jobs {p['suggested_jobs']}）")
    return "\n".join(lines)
