"""Locate FFmpeg and LaTeX in local installations or PATH."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin"

FFMPEG_CANDIDATES = [
    BIN / "ffmpeg.exe",
    BIN / "ffmpeg",
]

LATEX_BIN_CANDIDATES = [
    Path(os.environ.get("LOCALAPPDATA", "")) / "miktex-portable/texmfs/install/miktex/bin/x64",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64",
    Path(r"C:\Program Files\MiKTeX\miktex\bin\x64"),
    Path(r"C:\texlive\2025\bin\windows"),
]


def ffmpeg_bin() -> Path | None:
    for p in FFMPEG_CANDIDATES:
        if p.exists():
            return p
    exe = shutil.which("ffmpeg")
    return Path(exe) if exe else None


def latex_bin() -> Path | None:
    for p in LATEX_BIN_CANDIDATES:
        if (p / "latex.exe").exists() or (p / "latex").exists():
            return p
    exe = shutil.which("latex")
    return Path(exe).parent if exe else None


def env() -> dict[str, str]:
    """给子进程用的环境：把 ffmpeg 目录与 LaTeX 目录前置到 PATH。"""
    e = dict(os.environ)
    dirs: list[str] = []
    f = ffmpeg_bin()
    if f:
        dirs.append(str(f.parent))
    t = latex_bin()
    if t:
        dirs.append(str(t))
    e["PATH"] = os.pathsep.join(dirs + [e.get("PATH", "")])
    e.setdefault("PYTHONIOENCODING", "utf-8")
    return e


def python() -> str:
    import sys

    return sys.executable


def check() -> list[tuple[str, bool, str]]:
    """doctor 用的自检表。"""
    rows: list[tuple[str, bool, str]] = []
    f = ffmpeg_bin()
    rows.append(("ffmpeg", bool(f), str(f) if f else "未找到（放一份到 math-studio/bin/）"))
    def first_line(cmd: list[str]) -> str:
        proc = subprocess.run(cmd, capture_output=True, timeout=30, env=env())
        text = (proc.stdout or b"") + (proc.stderr or b"")
        return text.decode("utf-8", "replace").strip().splitlines()[0]

    if f:
        try:
            rows.append(("ffmpeg 版本", True, first_line([str(f), "-version"])))
        except Exception as exc:  # noqa: BLE001
            rows.append(("ffmpeg 版本", False, str(exc)))
    t = latex_bin()
    rows.append(("latex", bool(t), str(t) if t else "未找到 MiKTeX/TeX Live"))
    if t:
        exe = t / ("latex.exe" if os.name == "nt" else "latex")
        try:
            rows.append(("latex 版本", True, first_line([str(exe), "--version"])))
        except Exception as exc:  # noqa: BLE001
            rows.append(("latex 版本", False, str(exc)))
    try:
        import manim

        rows.append(("manim", True, getattr(manim, "__version__", "?")))
    except Exception as exc:  # noqa: BLE001
        rows.append(("manim", False, str(exc)))
    for mod in ("numpy", "scipy", "sympy", "yaml", "edge_tts", "PIL", "matplotlib", "av"):
        try:
            m = __import__(mod)
            rows.append((mod, True, getattr(m, "__version__", "ok")))
        except Exception as exc:  # noqa: BLE001
            rows.append((mod, False, str(exc)))
    import matplotlib.font_manager as fm

    names = {f.name for f in fm.fontManager.ttflist}
    rows.append(("中文字体 Microsoft YaHei", "Microsoft YaHei" in names, "msyh.ttc"))
    return rows

