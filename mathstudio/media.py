"""ffmpeg / 媒体探测。Windows 上优先用 imageio_ffmpeg 自带的 7.x 构建（带 libass）。"""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

_FFMPEG: str | None = None


def ffmpeg() -> str:
    global _FFMPEG
    if _FFMPEG:
        return _FFMPEG
    try:
        import imageio_ffmpeg

        _FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        _FFMPEG = "ffmpeg"
    return _FFMPEG


def _with_nostdin(args: list[str]) -> list[str]:
    """ffmpeg 在 Windows 下会等 stdin，后台跑就会挂住；所有调用都显式关掉。"""
    if args and args[0] == ffmpeg() and "-nostdin" not in args:
        return [args[0], "-nostdin", *args[1:]]
    return args


def run(args: list[str], cwd: str | Path | None = None, quiet: bool = True) -> subprocess.CompletedProcess:
    args = _with_nostdin(args)
    p = subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if p.returncode != 0 and quiet:
        raise RuntimeError(
            "命令失败：\n  " + " ".join(args) + "\n" + (p.stderr or "")[-3000:]
        )
    return p


_NVENC: bool | None = None


def has_nvenc() -> bool:
    """跑一次 0.2 秒的显存编码，确认这台机器真的能用 NVENC（不是只有编译进去）。"""
    global _NVENC
    if _NVENC is not None:
        return _NVENC
    try:
        p = subprocess.run(
            [ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error",
             "-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.2:r=30",
             "-c:v", "h264_nvenc", "-preset", "p5", "-f", "null", "-"],
            capture_output=True,
        )
        _NVENC = p.returncode == 0
    except Exception:  # noqa: BLE001
        _NVENC = False
    return _NVENC


def encoder_args(kind: str = "h264", crf: int = 20, preset: str = "veryfast",
                 nvenc_cq: int = 21, nvenc_preset: str = "p1") -> list[str]:
    """编码器参数：能上硬件就用硬件，否则回落 x264。kind 支持 h264 / hevc。

    实测（180 s / 1080p30，本机 4070 Ti Super）：nvenc p1 ≈ 716 fps、p5 ≈ 319 fps、
    x264 veryfast ≈ 471 fps、x264 medium ≈ 274 fps。p1 画质对图形/文字足够（码率更高），
    所以默认走 p1；需要更小体积时把 nvenc_preset 调成 p5。
    """
    want_hw = has_nvenc() and kind in ("h264", "hevc")
    if want_hw:
        enc = "h264_nvenc" if kind == "h264" else "hevc_nvenc"
        return ["-c:v", enc, "-preset", nvenc_preset, "-rc", "vbr", "-cq", str(nvenc_cq),
                "-b:v", "0", "-spatial_aq", "1", "-temporal_aq", "1", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p"]


def run_progress(args: list[str], cwd: str | Path | None = None, total_frames: int | None = None,
                 every: int = 300) -> subprocess.CompletedProcess:
    """跑 ffmpeg 并每 N 帧打一行进度（-progress pipe:1），避免"看不见的黑箱"。"""
    args = _with_nostdin(args)
    if "-progress" not in args:
        args = [*args, "-progress", "pipe:1", "-nostats"]
    p = subprocess.Popen(args, cwd=str(cwd) if cwd else None,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         encoding="utf-8", errors="replace")
    assert p.stdout is not None
    for line in p.stdout:
        if line.startswith("frame="):
            try:
                n = int(line.split("=", 1)[1].strip())
            except ValueError:
                continue
            if every and n and n % every < 5 and total_frames:
                print(f"    · {n}/{total_frames} 帧（{100.0 * n / total_frames:.0f}%）", flush=True)
    err = p.stderr.read() if p.stderr else ""
    rc = p.wait()
    if rc != 0:
        raise RuntimeError("命令失败：\n  " + " ".join(args) + "\n" + err[-3000:])
    return subprocess.CompletedProcess(args, rc, "", err)


def duration(path: str | Path) -> float:
    import av

    with av.open(str(path)) as c:
        if c.duration is not None:
            return c.duration / 1e6
        return float(c.streams.video[0].duration * c.streams.video[0].time_base)


def probe(path: str | Path) -> dict:
    import av

    with av.open(str(path)) as c:
        v = c.streams.video[0]
        a = c.streams.audio[0] if c.streams.audio else None
        return {
            "duration": c.duration / 1e6 if c.duration else None,
            "width": v.codec_context.width,
            "height": v.codec_context.height,
            "fps": float(v.average_rate) if v.average_rate else None,
            "frames": v.frames,
            "audio": bool(a),
            "audio_rate": a.codec_context.sample_rate if a else None,
            "audio_channels": a.codec_context.channels if a else None,
        }


def nframes(path: str | Path) -> int:
    """真实帧数（数视频包，不相信容器元数据）。"""
    import av

    n = 0
    with av.open(str(path)) as c:
        for _ in c.decode(video=0):
            n += 1
    return n


def silence_fraction(path: str | Path, threshold_db: float = -45.0, win: float = 0.1) -> float:
    p = run([ffmpeg(), "-hide_banner", "-nostats", "-i", str(path), "-af",
             f"silencedetect=n={threshold_db}dB:d={win}", "-f", "null", "-"])
    log = (p.stderr or "")
    sil = sum(float(x) for x in re.findall(r"silence_duration: ([\d.]+)", log))
    total = duration(path)
    return min(1.0, sil / total) if total else 0.0


def loudness(path: str | Path) -> dict:
    """整轨响度测量：重定向到文件 + 超时 + 按 (size, mtime) 缓存。

    管道 capture_output 在这台机器上会让 loudnorm 分析 pass 病态挂起（满核不退出），
    而 shell 重定向到文件同命令 19 秒跑完；故改走文件并加缓存。"""
    p = Path(path)
    cache = p.with_suffix(p.suffix + ".lufs.json")
    try:
        st = p.stat()
        if cache.exists():
            blob = json.loads(cache.read_text(encoding="utf-8"))
            if blob.get("key") == [st.st_size, st.st_mtime_ns]:
                return blob.get("meas") or {}
    except (OSError, ValueError):
        pass
    log = p.with_suffix(p.suffix + ".lufs.log")
    pat = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.S)
    with log.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(
            [ffmpeg(), "-hide_banner", "-nostats", "-i", str(p), "-af",
             "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
            stdout=subprocess.DEVNULL, stderr=fh,
        )
        # 这台机器上 python 拉起的 ffmpeg 在 loudnorm 打印 JSON 后会在退出路径空转满核；
        # JSON 一到手就主动结束它（bash 拉起则自行干净退出，无副作用）。
        deadline = time.time() + 600
        txt = ""
        while True:
            try:
                proc.wait(timeout=2)
                txt = log.read_text(encoding="utf-8", errors="replace")
                break
            except subprocess.TimeoutExpired:
                fh.flush()
                if pat.search(log.read_text(encoding="utf-8", errors="replace")):
                    proc.kill()
                    proc.wait(timeout=10)
                    break
                if time.time() > deadline:
                    proc.kill()
                    proc.wait(timeout=10)
                    break
    txt = txt or log.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", txt, re.S)
    meas = json.loads(m.group(0)) if m else {}
    try:
        st = p.stat()
        cache.write_text(json.dumps({"key": [st.st_size, st.st_mtime_ns], "meas": meas}),
                         encoding="utf-8")
    except OSError:
        pass
    return meas
