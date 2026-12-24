"""合成：分片 + 配音 + 字幕 + 响度归一 → build/<sequence>.mp4。

顺序固定：先按计划时长铺音频（每段 = 前置静音 + 语音 + 尾部静音），
再从词级时间轴生成 SRT，最后一次性烧字幕、混音、归一响度。

所有时间来自 timing.json；合成阶段不重新推算秒数。
"""

from __future__ import annotations

import json
from pathlib import Path

from . import cache
from .config import Project
from .media import encoder_args, ffmpeg, loudness, nframes, probe, run, run_progress, duration
from concurrent.futures import ThreadPoolExecutor
from .timeline import BeatSpan, plan

PUNCT_BREAK = "，、：；。！？…—"


def _srt_time(frame: int, fps: float) -> str:
    ms = int(round(frame * 1000.0 / fps))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


PUNCT_DROP = "，、；：,;:"
# edge-tts 词流里没有引号/书名号/括号：旁白文本在做词流对齐前也要去掉这些，
# 否则含这些符号的 beat 对齐失败、退到按字数切（丢标点、词被拦腰截断）。
QUOTE_STRIP = "“”‘’《》〈〉（）()【】「」『』'\""


def _norm_word(w) -> dict:
    if isinstance(w, dict):
        return {"text": w.get("text", ""), "start": float(w.get("start", 0)),
                "end": float(w.get("end", 0))}
    return {"text": str(w[0]), "start": float(w[1]), "end": float(w[2])}


def _clauses(text: str) -> list[str]:
    """按标点切成分句（标点留在句尾）。"""
    out, buf = [], ""
    for ch in text:
        buf += ch
        if ch in PUNCT_BREAK:
            out.append(buf)
            buf = ""
    if buf.strip():
        out.append(buf)
    return out


def cues(span: BeatSpan, words: list[dict], project: Project, text: str | None = None) -> list[dict]:
    """把词级边界切成字幕条：不超长、在标点处断、不把词切两半。

    text（带标点的旁白）如果和 words 的字流对得上，就先按标点分句、再把分句
    打包到 limit 字一屏——这样断句跟旁白一致，不会出现"吗对这正是关键在"这种
    半句话字幕。对不上（或没给 text）就退回按字计数切。
    """
    limit = int(project.subtitle_chars)
    t0 = span.start_frame
    toks = [_norm_word(w) for w in words]
    toks = [w for w in toks if w["text"]]
    out: list[dict] = []

    def emit(start_s: float, end_s: float, body: str) -> None:
        body = body.strip().rstrip(PUNCT_DROP)
        if not body:
            return
        start = int(round(start_s * project.fps)) + t0
        end = int(round(end_s * project.fps)) + t0
        if out and start < out[-1]["end_frame"]:
            start = out[-1]["end_frame"]
        end = max(start + 1, end)
        out.append({
            "start_frame": start,
            "end_frame": end,
            "start": _srt_time(start, project.fps),
            "end": _srt_time(end, project.fps),
            "text": body,
        })

    stream = "".join(w["text"] for w in toks)
    plain = "".join(ch for ch in (text or "") if ch not in PUNCT_BREAK and ch not in QUOTE_STRIP) if text else ""
    if text and plain.replace(" ", "") == stream.replace(" ", ""):
        # 位置 → 词索引（start 偏移表）
        offs, acc = [], 0
        for w in toks:
            offs.append(acc)
            acc += len(w["text"])

        def word_at(p: int) -> dict:
            k = 0
            while k + 1 < len(offs) and offs[k + 1] <= p:
                k += 1
            return toks[k]

        # 先把分句按 limit 切好（超长分句就地切片，标点留在最后一片），再打包
        pieces: list[str] = []
        pos = 0
        for cl in _clauses(text):
            body = "".join(ch for ch in cl if ch not in PUNCT_BREAK and ch not in QUOTE_STRIP)
            if not body:
                continue
            start_pos = pos
            pos += len(body)
            if len(body) > limit:
                # 在词边界上切：既不把词拦腰截成两屏，也不让两屏共用一个词
                # （共用词会让后一屏的 start 早于前一屏的 end，字幕互相重叠）。
                # 切片文本经 body→cl 映射保留标点（长分句不再丢标点）。
                starts = [offs[k] - start_pos for k in range(len(offs))
                          if start_pos < offs[k] < start_pos + len(body)]
                pos_in_cl = [0] * (len(body) + 1)
                bi = 0
                for ci, ch in enumerate(cl):
                    if ch not in PUNCT_BREAK and ch not in QUOTE_STRIP:
                        bi += 1
                        pos_in_cl[bi] = ci + 1
                cuts: list[int] = []
                i = 0
                while i < len(body):
                    j = min(len(body), i + limit)
                    if j < len(body):
                        cand = [s for s in starts if s > i]
                        if cand:
                            j = min(cand, key=lambda s: (abs(s - (i + limit)), -s))
                    cuts.append(j)
                    i = j
                # 尾部不留超短片（单字/两字单独成屏不好看）：整句均匀重排切点
                if cuts and len(body) - cuts[-1] < 3:
                    P = len(cuts)
                    fixed = []
                    for k in range(1, P):
                        tgt = k * len(body) / P
                        cand = [s for s in starts if s > 0]
                        if cand:
                            fixed.append(min(cand, key=lambda s: (abs(s - tgt), -s)))
                    # 保证严格递增且与刀数一致，否则放弃重排
                    ok = all(b > a for a, b in zip(fixed, fixed[1:])) and len(fixed) == P - 1
                    if ok:
                        cuts = fixed + [len(body)]
                i = 0
                for j in cuts:
                    pieces.append((start_pos + i, cl[pos_in_cl[i]:pos_in_cl[j]]))
                    i = j
            else:
                pieces.append((start_pos, cl))

        packs: list[tuple[float, float, str]] = []
        buf, buf_len, buf_start, buf_end = "", 0, None, None
        for start_pos, piece in pieces:
            body = "".join(ch for ch in piece if ch not in PUNCT_BREAK and ch not in QUOTE_STRIP)
            if not body:
                continue
            first, last = word_at(start_pos), word_at(start_pos + len(body) - 1)
            if buf and buf_len + len(body) > limit:
                packs.append((buf_start, buf_end, buf))
                buf, buf_len, buf_start, buf_end = "", 0, None, None
            if not buf:
                buf_start = first["start"]
            buf += piece
            buf_len += len(body)
            buf_end = last["end"]
        if buf:
            packs.append((buf_start, buf_end, buf))
        for s, e, body in packs:
            emit(s, e, body)
        return out

    # 退路：按字数切，不把词拦腰截断
    cur, text_len = [], 0

    def flush() -> None:
        nonlocal cur, text_len
        if cur:
            emit(cur[0]["start"], cur[-1]["end"], "".join(w["text"] for w in cur))
        cur, text_len = [], 0

    for w in toks:
        if cur and text_len + len(w["text"]) > limit:
            flush()
        cur.append(w)
        text_len += len(w["text"])
        if w["text"][-1] in PUNCT_BREAK and text_len >= limit * 0.45:
            flush()
    flush()
    return out


def to_srt(cues_: list[dict]) -> str:
    return "\n".join(
        f"{i}\n{c['start']} --> {c['end']}\n{c['text']}\n" for i, c in enumerate(cues_, 1)
    )


def _audio(project: Project, sequence: str, spans: list[BeatSpan]) -> Path:
    """按计划时长铺一条 48k 单声道音轨。"""
    if len(spans) > 40:  # 全片一条 filtergraph 会超 Windows 32k 命令行上限（WinError 206）
        return _audio_by_sequence(project, sequence, spans)
    out = project.audio / f"{sequence}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs: list[str] = []
    filters: list[str] = []
    for i, span in enumerate(spans):
        mp3 = project.audio / f"{span.beat}.mp3"
        if not mp3.exists():
            raise FileNotFoundError(f"缺配音：{mp3}（先跑 python -m mathstudio tts）")
        inputs += ["-i", str(mp3)]
        lead_ms = int(round(project.lead_in * 1000))
        dur = float(span.seconds)
        filters.append(
            f"[{i}:a]aresample=48000,aformat=channel_layouts=mono,"
            f"adelay={lead_ms}|{lead_ms},apad=pad_dur={dur:.6f},"
            f"atrim=0:{dur:.6f},asetpts=N/SR/TB[v{i}]"
        )
    labels = "".join(f"[v{i}]" for i in range(len(spans)))
    graph = ";".join(filters) + f";{labels}concat=n={len(spans)}:v=0:a=1[out]"
    total = float(sum(sp.seconds for sp in spans))
    run([ffmpeg(), "-y", *inputs, "-filter_complex", graph, "-map", "[out]",
         "-ar", "48000", "-ac", "1", "-t", f"{total:.6f}", str(out)])
    return out


def _audio_by_sequence(project: Project, sequence: str, spans: list[BeatSpan]) -> Path:
    """按 Sequence 分段铺 wav，再用 concat demuxer 拼成整片音轨。"""
    runs: list[tuple[str, list[BeatSpan]]] = []
    for sp in spans:
        if runs and runs[-1][0] == sp.sequence:
            runs[-1][1].append(sp)
        else:
            runs.append((sp.sequence, [sp]))
    parts = [_audio(project, sid, part) for sid, part in runs]
    out = project.audio / f"{sequence}.wav"
    lst = out.with_suffix(".concat.txt")
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    run([ffmpeg(), "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)])
    return out


def _measure_lufs(path: Path) -> float | None:
    """整轨积分响度（LUFS）。"""
    try:
        return float(loudness(str(path)).get("input_i"))
    except Exception:  # noqa: BLE001
        return None


LIMIT = 0.63          # 192 kHz 过采样下的限幅天花板 ≈ -4 dBFS，给 AAC 真峰留足余量
LIMIT_COMP = 3.1      # 限幅会削掉约 3 dB 平均电平，这里先补回来（成片后再精确校准）


def _gain_filter(path: Path, target: float = -16.0) -> str:
    """静态增益 + 限幅：语音 + 静音的轨道用恒定增益最稳，不会像动态归一那样压过头。"""
    cur = _measure_lufs(path)
    if cur is None:
        return f"alimiter=limit={LIMIT}"
    gain = max(-12.0, min(24.0, target - cur + LIMIT_COMP))
    # 4× 过采样后再限幅，压住采样点之间的真峰
    return (
        f"volume={gain:.2f}dB,aresample=192000,"
        f"alimiter=level_in=1:level_out=1:limit={LIMIT}:attack=5:release=60:asc=0:level=0,"
        f"aresample=48000"
    )


def _calibrate(path: Path, target: float = -16.0, tp_max: float = -2.0) -> None:
    """成片音轨收尾校准：量一次 LUFS/真峰，差得多就再补一次静态增益（带限幅）。"""
    meas = loudness(path)
    try:
        i = float(meas.get("input_i"))
        tp = float(meas.get("input_tp"))
    except (TypeError, ValueError):
        return
    resid = target - i
    if abs(resid) < 0.3 and tp <= tp_max:
        print(f"· 响度 {i:.2f} LUFS / 真峰 {tp:.2f} dBTP，无需校准")
        return
    gain = max(-3.0, min(3.0, resid))
    tmp = path.with_name(path.stem + ".cal.mp4")
    run([ffmpeg(), "-y", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0",
         "-c:v", "copy",
         "-af", f"volume={gain:.2f}dB,aresample=192000,"
                f"alimiter=level_in=1:level_out=1:limit={LIMIT}:attack=5:release=60:asc=0:level=0,"
                f"aresample=48000",
         "-c:a", "aac", "-b:a", "128k", "-ar", "48000", str(tmp)])
    tmp.replace(path)
    for junk in (path.with_suffix(path.suffix + ".lufs.json"),
                 path.with_suffix(path.suffix + ".lufs.log")):
        junk.unlink(missing_ok=True)
    print(f"· 响度校准：{i:.2f} → {i + gain:.2f} LUFS（真峰 {tp:.2f} dBTP，增益 {gain:+.2f} dB）")


def style_for(project) -> str:
    """字幕样式。MarginV/FontSize 用 ASS 脚本单位（PlayResY=288）。

    studio.yaml 可用 subtitle_margin_v / subtitle_font_size 覆盖：画面底部自带
    关键行（y 到 -3.2）的片子需要把字幕压到贴底，否则会和画面文字叠在一起。
    """
    cfg = project.cfg
    font = cfg.get("subtitle_font") or cfg.get("font") or "Microsoft YaHei"
    margin = int(cfg.get("subtitle_margin_v", 14))
    size = int(cfg.get("subtitle_font_size", 17))
    halo = float(cfg.get("subtitle_halo", 1))

    def col(key: str, default: str) -> str:
        v = str(cfg.get(key, default)).lstrip("#")
        r, g, b = v[0:2], v[2:4], v[4:6]
        return f"&H00{b}{g}{r}".upper()

    # 纸色底的片子把字幕做成"墨字 + 纸色描边"，白字黑边会像贴上去的一层塑料
    return (
        f"FontName={font},FontSize={size},"
        f"PrimaryColour={col('subtitle_color', '#FFFFFF')},"
        f"OutlineColour={col('subtitle_outline_color', '#64000000')},"
        f"BorderStyle=1,Outline={halo:g},Shadow=0,"
        f"Alignment=2,MarginV={margin}"
    )


def _seg_srt(cues_: list[dict], a: int, b: int, fps: float, path: Path) -> Path:
    """切出 [a,b) 帧的字幕，时间轴平移回 0（-ss 之后 PTS 从 0 起）。"""
    rows = []
    for c in cues_:
        if c["end_frame"] <= a or c["start_frame"] >= b:
            continue
        st = max(a, c["start_frame"])
        en = min(b, c["end_frame"])
        if en <= st:
            continue
        rows.append(f"{_srt_time(st - a, fps)} --> {_srt_time(en - a, fps)}\n{c['text']}")
    path.write_text("\n\n".join(f"{i}\n{r}" for i, r in enumerate(rows, 1)) + ("\n" if rows else ""),
                    encoding="utf-8")
    return path


def _burn_segments(project: Project, clip: Path, cues_: list[dict], plan_frames: int,
                   planned: float, n: int) -> list[Path]:
    """把烧字幕+编码切成 n 段并行，再 copy 拼接。

    libass 是单线程逐帧的，长片里它就是瓶颈；切成 n 段后 n 个进程各烧一段，
    编码器也随段并行（有 NVENC 时由显卡分担）。
    """
    segdir = project.build / "burn"
    segdir.mkdir(parents=True, exist_ok=True)
    bounds = [round(plan_frames * i / n) for i in range(n + 1)]
    parts: list[Path] = []

    def one(i: int) -> Path:
        a, b = bounds[i], bounds[i + 1]
        if b <= a:
            return None  # type: ignore[return-value]
        start = a / project.fps
        dur = (b - a) / project.fps
        sr = _seg_srt(cues_, a, b, project.fps, segdir / f"seg{i:02d}.srt")
        # 中间产物用 MPEG-TS：它的时间戳是显式的，concat 后不会把整片平均帧率算漂
        out = segdir / f"seg{i:02d}.ts"
        vf = f"subtitles={sr.name}:force_style='{style_for(project)}'"
        if i == n - 1:
            vf += ",tpad=stop_mode=clone:stop_duration=0.5"
        # 只给 -ss + -frames:v：用 -t 时首尾各多一帧，拼起来成片帧率会漂成 30.0188
        cmd = [ffmpeg(), "-y", "-ss", f"{start:.6f}", "-i", str(clip),
               "-vf", vf, *encoder_args("h264", crf=18), "-an", "-r", str(project.fps),
               "-video_track_timescale", "90000",
               "-frames:v", str(b - a), str(out)]
        run(cmd, cwd=segdir)
        # 偶发：关键帧对齐会让某段多出 1 帧，拼起来整片帧率就漂成 30.0188。
        # 这里数帧、按帧精确裁/补，保证每段恰好 want 帧。
        want = b - a
        got = nframes(out)
        if got != want:
            fix = f"trim=end_frame={want},setpts=PTS-STARTPTS" if got > want else f"tpad=stop_mode=clone:stop={want - got}"
            run([ffmpeg(), "-y", "-i", str(out), "-vf", fix, *encoder_args("h264", crf=18),
                 "-an", "-r", str(project.fps), "-video_track_timescale", "90000",
                 "-frames:v", str(want), str(out)], cwd=segdir)
        return out

    workers = max(1, min(n, int(project.cfg.get("max_parallel_burns", 8))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(one, range(n)):
            if part is not None:
                parts.append(part)
    return parts


def _burn(project: Project, clip: Path, audio: Path, cues_: list[dict], planned: float, out: Path) -> None:
    """分段并行烧字幕 → 拼接 → 与配音合成 → 静态增益 + 限幅。"""
    plan_frames = int(round(planned * project.fps))
    # 时间轴按帧对齐后，成片时长必须正好是 frames/fps；否则容器会记成 30.0088 fps
    planned = plan_frames / project.fps
    segs = int(project.cfg.get("burn_segments", 8))
    segs = max(1, min(segs, plan_frames // (project.fps * 3)))  # 每段至少 3 秒
    if segs > 1:
        parts = _burn_segments(project, clip, cues_, plan_frames, planned, segs)
        burned = _concat(parts, project.build / "burn" / "joined.mp4")
    else:
        sr = project.build / "burn" / "all.srt"
        sr.parent.mkdir(parents=True, exist_ok=True)
        sr.write_text(to_srt(cues_), encoding="utf-8")
        burned = project.build / "burn" / "joined.mp4"
        run([ffmpeg(), "-y", "-i", str(clip),
             "-vf", f"tpad=stop_mode=clone:stop_duration=0.2,"
                    f"subtitles={sr.name}:force_style='{style_for(project)}'",
             *encoder_args("h264", crf=18), "-an", "-r", str(project.fps),
             "-frames:v", str(plan_frames), str(burned)], cwd=sr.parent)

    cmd = [
        ffmpeg(), "-y",
        "-i", str(burned),
        "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-af", _gain_filter(audio),
        # 单声道旁白 128k 足够；实测 192k 会掉进 aac 的慢路径（180 s 从 1.8 s 变 10 s）
        "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
        "-t", f"{planned:.6f}",
        str(out),
    ]
    if project.cfg.get("faststart", False):
        # 网页边下边播才需要；它要二次写整个文件，长片会多花几十秒
        cmd[-1:-1] = ["-movflags", "+faststart"]
    run_progress(cmd, total_frames=plan_frames)
    _calibrate(out)


def _prepare(project: Project, sequence: str, timing: dict, spans: list[BeatSpan],
             include_sequence: bool = False):
    all_cues, beats = [], []
    for span in spans:
        rec = timing["beats"][span.beat]
        cs = cues(span, rec["words"], project, rec.get("text"))
        beat = {"beat": span.beat}
        if include_sequence:
            beat["sequence"] = span.sequence
        beat["cues"] = cs
        beats.append(beat)
        all_cues += cs
    srt_file = project.audio / f"{sequence}.srt"
    srt_file.parent.mkdir(parents=True, exist_ok=True)
    srt_file.write_text(to_srt(all_cues), encoding="utf-8")
    return beats, all_cues, srt_file


def _emit(project: Project, clip: Path, sequence: str, spans: list[BeatSpan],
          beats: list[dict], all_cues: list[dict], srt_file: Path, identity: dict,
          out: Path) -> dict:
    audio = _audio(project, sequence, spans)
    planned = float(sum(s.seconds for s in spans))
    if sequence == "film" and project.cfg.get("local_music"):
        from .local_audio import mix
        audio = mix(project, audio, planned)
    _burn(project, clip, audio, all_cues, planned, out)
    info = probe(out)
    loud = loudness(out)
    manifest = {
        **identity,
        "output": str(out),
        "fps": project.fps,
        "frames": info.get("frames"),
        "duration": info.get("duration"),
        "planned_duration": round(sum(s.frames for s in spans) / project.fps, 6),
        "planned_frames": sum(s.frames for s in spans),
        "subtitles": len(all_cues),
        "audio_lufs": loud.get("input_i"),
        "audio_peak": loud.get("input_tp"),
        "srt": str(srt_file),
    }
    project.build.mkdir(parents=True, exist_ok=True)
    (project.build / f"compose_{sequence}.json").write_text(
        json.dumps({"manifest": manifest, "beats": beats}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return manifest


def make(project: Project, sequence: str) -> dict:
    timing = project.timing()
    spans = plan(timing, project.fps)
    clip = project.clips / f"{sequence}.mp4"
    if not clip.exists():
        raise FileNotFoundError(f"缺分片：{clip}（先跑 python -m mathstudio render）")
    beats, all_cues, srt_file = _prepare(project, sequence, timing, spans)
    return _emit(project, clip, sequence, spans, beats, all_cues, srt_file,
                 {"sequence": sequence}, project.build / f"{sequence}.mp4")


def _concat(clips: list[Path], out: Path) -> Path:
    """同参数分片直接拼（concat demuxer），不重编码。"""
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{c.as_posix()}'\n" for c in clips), encoding="utf-8")
    run([ffmpeg(), "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)])
    return out



def _normalize_clips(project: Project, order: list[str], spans: list[BeatSpan]) -> list[Path]:
    """把每个分片精确裁/补到「计划帧数」。

    渲染时动画会超出计划 1~14 帧，拼接后成片的帧号就比时间轴的帧号越走越晚，
    事件账本（Q-A5）按时间轴帧号去成片里取像素证据就会取到动画之前的静止画面。
    这里把每个分片对齐到计划长度，成片的第 N 帧就是时间轴的第 N 帧。
    """
    want_by_seq: dict[str, int] = {}
    for s in spans:
        want_by_seq[s.sequence] = want_by_seq.get(s.sequence, 0) + s.frames
    exact = project.build / "clips_exact"
    exact.mkdir(parents=True, exist_ok=True)

    def one(sid: str) -> Path:
        src = project.clips / f"{sid}.mp4"
        want = want_by_seq.get(sid)
        have = nframes(src)
        if not want or have == want:
            return src
        dst = exact / f"{sid}.mp4"
        if (dst.exists() and nframes(dst) == want
                and dst.stat().st_mtime_ns >= src.stat().st_mtime_ns):
            return dst  # 已对齐且不旧于源分片的归一产物直接复用
        cmd = [ffmpeg(), "-y", "-i", str(src)]
        if have < want:
            cmd += ["-vf", f"tpad=stop_mode=clone:stop={want - have}"]
        cmd += ["-frames:v", str(want), "-an",
                *encoder_args("h264", crf=16), "-r", str(project.fps), str(dst)]
        run(cmd)
        got = nframes(dst)
        if got != want:
            print(f"提醒：{sid} 归一到 {got} 帧，计划 {want} 帧（差 {got - want}）")
        return dst

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(one, order))


def make_film(project: Project, sequences: list[str] | None = None, force: bool = False) -> dict:
    """多 Sequence 成片：拼分片 → 铺全片音轨 → 烧全片字幕 → 归一响度。"""
    timing = project.timing()
    spans = plan(timing, project.fps)
    order = sequences or [s.id for s in project.board.sequences]
    clips = [project.clips / f"{sid}.mp4" for sid in order]
    for c in clips:
        if not c.exists():
            raise FileNotFoundError(f"缺分片：{c}（先跑 python -m mathstudio render）")

    final = project.build / "final.mp4"
    deps = {
        "timing": cache.file_digest(project.timing_file),
        "studio": cache.file_digest(project.dir / "studio.yaml"),
        "clips": [cache.file_digest(c) for c in clips],
        "code": cache.file_digest(Path(__file__)),
    }
    if project.cfg.get("local_music"):
        deps["music"] = cache.file_digest(project.dir / project.cfg["local_music"]["file"])
        deps["mix"] = cache.file_digest(Path(__file__).with_name("local_audio.py"))
    if not force and cache.is_fresh(final, deps):
        n = nframes(final)
        print(f"· 成片未变，跳过合成：{final}（{n} 帧）")
        return {"output": str(final), "frames": n, "cached": True}

    clips = _normalize_clips(project, order, spans)
    joined = _concat(clips, project.build / "assembly.mp4")

    beats, all_cues, srt_file = _prepare(project, "film", timing, spans, include_sequence=True)
    out = _emit(project, joined, "film", spans, beats, all_cues, srt_file,
                {"sequences": order}, final)
    cache.mark(final, deps)
    return out
