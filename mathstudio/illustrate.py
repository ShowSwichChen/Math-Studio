"""插图后端：把 HTML/SVG/Canvas 渲染成静帧，再交给 Manim 当素材。

定位：这是 BB-Video 那类"手绘/插画/人物"能力在本项目里的入口，只管**画面素材**，
不管时间轴、旁白和断言——那些仍由 storyboard / timing / claims 负责。
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

EDGE = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]


def browser() -> str:
    for p in EDGE:
        if Path(p).exists():
            return p
    for name in ("msedge", "chrome", "chromium"):
        hit = shutil.which(name)
        if hit:
            return hit
    raise SystemExit("找不到 Chromium 内核（Edge/Chrome），插图后端不可用")


def render(html: str | Path, out: str | Path, width: int = 1920, height: int = 1080,
           wait_ms: int = 700) -> Path:
    """把本地 HTML 截成 PNG（透明背景由页面自己的 CSS 决定）。"""
    html = Path(html).resolve()
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ms_edge_") as tmp:
        cmd = [
            browser(),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            f"--window-size={width},{height}",
            f"--user-data-dir={tmp}",
            f"--screenshot={out}",
            f"--virtual-time-budget={wait_ms}",
            html.as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if not out.exists():
            raise SystemExit(f"截图失败（{proc.returncode}）：{proc.stderr.decode('utf-8', 'replace')[-400:]}")
    return out


def still(project, name: str, out: str | Path | None = None, **kw) -> Path:
    """渲染 `<project>/assets/<name>.html` 到 `<project>/build/stills/<name>.png`。"""
    src = Path(project.dir) / "assets" / f"{name}.html"
    if not src.exists():
        raise SystemExit(f"没有插图源：{src}")
    dst = Path(out) if out else Path(project.build) / "stills" / f"{name}.png"
    return render(src, dst, **kw)
