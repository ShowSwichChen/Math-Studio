"""渲染：一个 Sequence 一个 Manim 场景 → build/clips/<sequence>.mp4。

不做逐 beat 分片再拼接：Sequence 是一个连续场景，切开就破坏了
跨 beat 的对象身份与相机连续性——那正是 SequenceScene 存在的理由。
时长由 `SequenceScene.finish()` 在渲染时自检（偏差 > 2 帧直接报错）。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import cache, toolchain
from .config import ROOT, Project

PRESETS = {
    # 名字: (manim 质量, 分辨率, fps 覆盖)
    "sketch": ("-ql", "960,540", None),      # 快速看构图与节奏
    "draft": ("-qm", "960,540", None),
    "preview": ("-qh", "1280,720", None),
    "production": ("-qh", "1920,1080", None),
    "master": ("-qk", "3840,2160", None),
}


def discover_scene(project: Project, sequence: str) -> tuple[Path, str]:
    sb = project.board.sequence(sequence)
    scene_file = project.dir / sb.scene
    if scene_file.suffix != ".py" or not scene_file.exists():
        candidates = [
            project.dir / "scenes" / f"{sb.scene}.py",
            ROOT / "mathstudio" / "scenes" / f"{sb.scene}.py",
            project.dir / f"{sb.scene}.py",
        ]
        for c in candidates:
            if c.exists():
                scene_file = c
                break
    if not scene_file.exists():
        raise FileNotFoundError(f"找不到场景文件：{scene_file}")
    if getattr(sb, "scene_class", ""):
        return scene_file, sb.scene_class
    classes = []
    for line in scene_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("class ") and "(" in line:
            name = line.split("class ", 1)[1].split("(", 1)[0].strip()
            classes.append(name)
    if not classes:
        raise ValueError(f"{scene_file} 里没有 class")
    return scene_file, classes[-1]


def make_all(project: Project, preset: str = "production", force: bool = False,
             jobs: int = 0) -> list[dict]:
    """渲染所有 Sequence，默认按 CPU 核数并发（每个 Sequence 一个 manim 子进程）。

    并发是"按 Sequence 切进程"，不是把一帧拆开：每个进程有独立 media_dir 与
    独立 TeX 缓存锁，所以不会互相踩。jobs<=1 时退回串行。
    """
    seqs = list(project.board.sequences)
    if not seqs:
        return []
    if jobs <= 0:
        jobs = int(project.cfg.get("render_jobs", 0)) or min(4, os.cpu_count() or 2)
    jobs = max(1, min(jobs, len(seqs)))

    if jobs == 1:
        return [make(project, s.id, preset=preset, force=force) for s in seqs]

    out: list[dict | None] = [None] * len(seqs)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = {
            pool.submit(make, project, s.id, preset=preset, force=force): i
            for i, s in enumerate(seqs)
        }
        for fut in as_completed(futs):
            i = futs[fut]
            out[i] = fut.result()
    return [o for o in out if o]


_IMPORT_RE = re.compile(
    r"^[ \t]*(?:from[ \t]+(\.{0,2})?([\w.]*)[ \t]+import[ \t]+([^\n#]+)"
    r"|import[ \t]+(mathstudio(?:\.[\w]+)*)[ \t]*(?:as[ \t]+\w+)?[ \t]*$)",
    re.M,
)


def _module_map() -> dict[str, Path]:
    """包内所有模块的点分名 → 文件路径（`__init__.py` 记为其包名）。"""
    pkg = Path(__file__).resolve().parent
    out = {}
    for p in pkg.rglob("*.py"):
        parts = list(p.relative_to(pkg.parent).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        out[".".join(parts)] = p
    return out


def _package_edges(path: Path, source: str) -> set[str]:
    """一个模块源码里能 import 到的本包模块（含函数内的惰性 import；宁可多算）。"""
    pkg_root = Path(__file__).resolve().parent.parent
    try:
        parts = list(path.relative_to(pkg_root).with_suffix("").parts)
    except ValueError:        # 场景文件不在包里（项目自己的 scenes/）：没有相对导入的锚点
        parts = []
    if path.name != "__init__.py":
        parts = parts[:-1]
    pkg = ".".join(parts)
    edges: set[str] = set()
    for level, base, names, plain in _IMPORT_RE.findall(source):
        if plain:
            edges.add(plain)
            continue
        base = base.strip()
        names = [n.strip().split(" ")[0] for n in names.split(",") if n.strip()]
        anchor = base
        if level:
            anchor = pkg
            for _ in range(len(level) - 1):
                anchor = anchor.rpartition(".")[0]
        if base:
            edges.add(f"{anchor}.{base}" if level else base)
            if not level:
                edges.update(f"{base}.{n}" for n in names)
        else:
            edges.update(f"{anchor}.{n}" for n in names)
    return edges


def package_digest(scene_file: Path) -> tuple[str, list[str]]:
    """场景实际 import 到的 mathstudio 模块及其传递依赖的哈希。

    改 scene.py / visuals.py → 依赖它们的分片失效；改 cli.py / qa.py → 不失效。
    整包哈希会让改一行提示文案也触发全量重渲，太粗。
    """
    modules = _module_map()
    seen: set[str] = set()
    queue = [m for m in _package_edges(scene_file, scene_file.read_text(encoding="utf-8"))
             if m in modules]
    while queue:
        m = queue.pop()
        if m in seen:
            continue
        seen.add(m)
        for nxt in _package_edges(modules[m], modules[m].read_text(encoding="utf-8")):
            if nxt in modules and nxt not in seen:
                queue.append(nxt)
    return cache.digest(*sorted((m, cache.file_digest(modules[m])) for m in seen)), sorted(seen)


def data_deps(project: Project, model: str) -> dict:
    """这个 Sequence 依赖的数据文件哈希。

    - data/<model>.npz（若存在）
    - data/<model>.meta.json 里声明的 inputs / outputs（相对项目目录）
    - meta 的 params（例如体渲染的帧数、步长、vmax）
    meta 文件本身不进哈希：里面有 wall_seconds，每次重算都变，会让缓存永远失效。
    """
    out: dict = {}
    if not model:
        return out
    npz = project.data / f"{model}.npz"
    if npz.exists():
        out["npz"] = cache.file_digest(npz)
    mp = project.data / f"{model}.meta.json"
    if mp.exists():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta = {}
        if isinstance(meta.get("params"), dict):
            out["params"] = cache.digest(sorted(meta["params"].items(), key=lambda kv: str(kv[0])))
        for i, rel in enumerate(list(meta.get("inputs", [])) + list(meta.get("outputs", []))):
            p = Path(str(rel))
            if not p.is_absolute():
                p = project.dir / p
            out[f"file{i}:{p.name}"] = cache.file_digest(p)
    return out


def make(project: Project, sequence: str, preset: str = "production", force: bool = False) -> dict:
    sb = project.board.sequence(sequence)
    scene_file, cls = discover_scene(project, sequence)
    quality, res, _ = PRESETS[preset]
    out = project.clips / f"{sequence}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    # 每个 Sequence 一个 media_dir：并发时 manim 的 TeX 缓存目录（media/Tex）
    # 是全局共享的，清理 .log 时会在多进程间撞 WinError 32，整段渲染直接崩。
    media = project.build / "media" / sequence

    # 内容哈希而不是 mtime：重算数据、改 claims、换 preset、改 mathstudio 源码，都必须让分片失效
    codec = str(project.cfg.get("video_codec", "libx264"))
    deps = {
        "scene": cache.file_digest(scene_file),
        "timing": cache.file_digest(project.timing_file),
        "storyboard": cache.file_digest(project.storyboard),
        "studio": cache.file_digest(project.dir / "studio.yaml"),
        "claims": cache.file_digest(project.claims_file),
        "preset": preset,
        "fps": project.fps,
        "codec": codec,
        "class": cls,
    }
    deps["pkg"], deps["modules"] = package_digest(scene_file)
    # 场景读了哪几份数据，storyboard 的 `model:` 就列哪几个（逗号分隔）；每份的依赖都要进哈希
    for model in sb.models:
        part = data_deps(project, model)
        if len(sb.models) > 1:
            part = {f"{model}:{k}": v for k, v in part.items()}
        deps.update(part)
    if not force and out.exists() and cache.is_fresh(out, deps):
        return {"sequence": sequence, "status": "skipped", "output": str(out)}

    env = toolchain.env()
    env["MATHSTUDIO_PROJECT"] = str(project.dir.resolve())
    env["MATHSTUDIO_SEQUENCE"] = sequence
    env["PYTHONPATH"] = str(toolchain.ROOT) + (
        (";" + env["PYTHONPATH"]) if env.get("PYTHONPATH") else ""
    )
    # 编码与并发：0.21+ 才有 --max-inflight-encoders（渲染与编码重叠）
    inflight = int(project.cfg.get("max_inflight_encoders", 4))
    cmd = [
        toolchain.python(), "-m", "manim",
        quality, "--fps", str(project.fps), "-r", res,
        "--media_dir", str(media), "-o", sequence,
        "--max-inflight-encoders", str(inflight),
        str(scene_file), cls,
    ]
    if codec and codec != "libx264":
        scene_index = cmd.index(str(scene_file))
        cmd[scene_index:scene_index] = ["--video-codec", codec]
    timeout = int(project.cfg.get("render_timeout", 3600))
    # 不用管道接 stdout/stderr：manim 的进度条是海量 \r 输出，管道在个别环境里
    # 会把进程写崩（本机实测：同一命令直跑成功、经管道必挂在第 71 个动画且无 traceback）。
    # 直接落盘还顺带保证失败时有完整日志可看。
    logs = project.build / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{sequence}.render.log"
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True,
                              env=env, cwd=str(toolchain.ROOT), timeout=timeout)
    if proc.returncode != 0:
        blob = log_path.read_text(encoding="utf-8", errors="replace")
        keep = [ln for ln in blob.replace("\r", "\n").splitlines()
                if ln.strip() and "it/s]" not in ln and "s/it]" not in ln
                and not ln.startswith("     ")]
        raise RuntimeError(
            f"manim 渲染失败（完整日志 {log_path}）：\n" + "\n".join(keep[-18:])
        )

    found = list((media / "videos").rglob(f"{sequence}.mp4"))
    if not found:
        raise FileNotFoundError(f"manim 没产出 {sequence}.mp4（media_dir={media}）")
    # 同一 media 目录下可能留着别的 preset 的旧输出（1080p30 与 540p30 并存），
    # rglob 顺序不保证——曾把旧分片当新产物拷走。优先当前 preset 的分辨率目录，
    # 没有则取 mtime 最新的一个。
    want = res.replace(" ", "") + "p" + str(project.fps)
    preferred = [f for f in found if want in str(f.parent)]
    out_src = (preferred or sorted(found, key=lambda f: f.stat().st_mtime))[-1]
    shutil.copy2(out_src, out)

    meta = {
        "sequence": sequence,
        "class": cls,
        "scene_file": str(scene_file),
        "preset": preset,
        "output": str(out),
        "fps": project.fps,
        "resolution": res,
    }
    cache.mark(out, deps, {"preset": preset, "class": cls})
    (project.build / f"render_{sequence}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return meta
