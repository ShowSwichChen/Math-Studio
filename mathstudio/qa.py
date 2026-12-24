"""质检：数学 / 数值 / 视觉 / 音频同步 四类，输出 qa_report.json。

规则来自 MVP 规格（阈值可在 `studio.yaml` 覆盖）：
  Q-M1  核心断言全部 verified，且软状态旁白带限定词
  Q-N1  相对离散 L2 ≤ 1e-3（只对时间推进解）
  Q-N2a max ‖∇·u‖/‖u‖ ≤ 1e-10（所有数值数据）
  Q-N2b 能量预算相对误差 ≤ 1e-4（只对时间推进解）
  Q-N3  快照落在整数帧上（|t·fps − round| < 1e-6）
  Q-V1  关键帧存在、有内容、对比度足够
  Q-V2  无遮挡/溢出/错字（机器只预检，需人看）
  Q-A1  成片帧数与计划差 ≤ 2
  Q-A2  fps / 分辨率与配置严格一致
  Q-A5  事件账本：|actual − expected| ≤ 2 帧，且成片在 expected_frame 前后**画面确实变了**
        （像素证据来自解码成片，不来自渲染时钟——时钟只是计划时间的回声）

**按 validation_scope 选检查项**：解析初值没有时间推进，不能拿 L2/能量预算去套；
数据文件必须在 meta 里声明 scope，否则 Q-N5（覆盖）直接 FAIL——宁可报错，也不要
悄悄只检一份数据。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import Project
from .media import ffmpeg, loudness, probe, run
from .timeline import as_time, frame_at, plan

DEFAULT_KEYFRAMES = (0.0, 1.5, 3.0, 4.5, 6.0)
SCOPE_TIME = "time-dependent"
SCOPE_INITIAL = "initial-condition"
SCOPE_RENDER = "rendering"

# Q-A5 像素证据：比较锚点前 PIXEL_BEFORE 帧与锚点后 PIXEL_AFTER 帧。
# 阈值来自本机实拍（taylor_green 成片，14 个真实事件：均值差 0.40–23，变化占比 ≥ 0.14%）；
# x264 对静止帧几乎不产生残差（≈0）。两者同时低于阈值才判「画面没动」。
PIXEL_BEFORE = 4
PIXEL_AFTER = 10
PIXEL_MIN_MEAN = 0.1      # 0–255 灰度上的平均绝对差
PIXEL_MIN_FRAC = 1e-4     # |Δ| > 12 的像素占比
LEDGER_TOLERANCE = 2


def _check(cid: str, severity: str, status: str, detail: str, **extra) -> dict:
    row = {"id": cid, "severity": severity, "status": status, "detail": detail}
    row.update(extra)
    return row


def keyframes(project: Project, sequence: str, out_dir: Path,
              times: tuple[float, ...] | None = None) -> list[Path]:
    """在**关键事件时刻**抽帧，不是定时抽帧。times 显式传入，不改模块全局。"""
    times = tuple(times or DEFAULT_KEYFRAMES)
    out_dir.mkdir(parents=True, exist_ok=True)
    video = project.build / ("final.mp4" if sequence == "film" else f"{sequence}.mp4")
    frames = []
    for t in times:
        f = frame_at(as_time(t), project.fps)
        p = out_dir / f"t{t:04.1f}_f{f:04d}.jpg"
        run([ffmpeg(), "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video),
             "-frames:v", "1", "-q:v", "2", str(p)])
        if p.exists():
            frames.append(p)
    return frames


def _ink_stats(jpg: Path, bg_luma: float) -> tuple[float, float]:
    """有内容比例（比背景亮 18 级以上的像素）与动态范围（p99−p1）。"""
    from PIL import Image
    import numpy as np

    a = np.asarray(Image.open(jpg).convert("L")).astype("float32")
    # 极性无关：深色纸上"比背景亮"永远不成立，浅色纸上"比背景暗"同理。
    # 这里量的是与背景的差，深浅两种纸都能用；阈值仍是 18 级。
    diff = np.abs(a - bg_luma)
    ink = float((diff > 18).mean())
    # 动态范围只在"内容像素"上量：整幅 p99−p1 在米白纸（内容占比 <1%）上
    # 会两头都落在纸纹上，量出来只有十几级，与"画面有没有东西"无关。
    if ink > 0.0:
        d = diff[diff > 18]
        rng = float(np.percentile(d, 99) - np.percentile(d, 1))
    else:
        rng = 0.0
    return round(ink, 4), round(rng, 1)


def make_film(project: Project) -> dict:
    """全片质检：关键帧按 Sequence 取（每段开头与结尾各一张）。"""
    spans = plan(project.timing(), project.fps)
    total = float(sum(s.seconds for s in spans))
    times: list[float] = []
    for seq in project.board.sequences:
        mine = [s for s in spans if s.sequence == seq.id]
        if not mine:
            continue
        a = float(mine[0].start)
        b = float(mine[-1].start + mine[-1].seconds)
        times.append(round(min(b - 0.4, a + 1.4), 3))
        times.append(round(max(a + 0.6, b - 1.6), 3))
    times = sorted(set(times)) or [0.5, total - 1.0]
    return make(project, "film", times=tuple(times[:10]))


def _numerical_claims(project: Project) -> list[str]:
    """哪些断言声称自己有数值证据（evidence.numerical=passed）。

    纯描述性影片（拓扑、示意图讲解）没有任何数值对象，不该被数值门禁拦下；
    只有当某条断言**声称**跑了数值而 build/data 里确实没有东西时，才是缺口。
    """
    try:
        from . import claims as claims_mod

        return [c.id for c in claims_mod.load(project.claims_file)
                if c.ev("numerical").get("state") == "passed"]
    except Exception:  # noqa: BLE001 —— 断言读不出来由 Q-M1 报，这里不重复报错
        return []


def _numbers(project: Project, checks: list[dict]) -> None:
    """Q-N 系列：按 validation_scope 选择检查项，遍历 build/data 下所有 npz。"""
    from .dataio import load as load_data

    files = sorted(project.data.glob("*.npz"))
    if not files:
        promised = _numerical_claims(project)
        checks.append(_check(
            "Q-N0", "numerical", "FAIL" if promised else "PASS",
            f"build/data/ 下没有 .npz，但 {promised} 声称有数值证据"
            if promised else
            "本片没有数值对象（没有断言声称数值证据），数值门禁不适用",
            numerical_claims=promised,
        ))
        return

    rows: list[dict] = []
    for f in files:
        try:
            ds = load_data(f)
            meta = ds.meta or {}
        except Exception as exc:  # noqa: BLE001
            checks.append(_check("Q-N0", "numerical", "FAIL", f"{f.name} 读不出来：{exc}"))
            continue
        c = meta.get("checks", {}) or {}
        rows.append({
            "file": f.name,
            "scope": meta.get("validation_scope", ""),
            "kind": meta.get("model_kind", ""),
            "checks": c,
            "t": ds["t"].tolist() if "t" in ds.files else None,
        })

    unknown = [r["file"] for r in rows if r["scope"] not in (SCOPE_TIME, SCOPE_INITIAL, SCOPE_RENDER)]
    checks.append(_check(
        "Q-N5", "numerical", "PASS" if not unknown else "FAIL",
        f"{len(rows)} 份数据，全部声明了 validation_scope"
        if not unknown else f"这些数据没声明 validation_scope：{unknown}",
        datasets=[{k: r[k] for k in ("file", "scope", "kind")} for r in rows],
    ))

    def pick(scope: str, key: str) -> list[tuple[str, float]]:
        out = []
        for r in rows:
            if r["scope"] != scope:
                continue
            v = r["checks"].get(key)
            if v is not None:
                out.append((r["file"], float(v)))
        return out

    def threshold(cid: str, values: list[tuple[str, float]], limit: float,
                  label: str, empty: str) -> None:
        if not values:
            checks.append(_check(cid, "numerical", "PASS", empty))
            return
        bad = [(n, v) for n, v in values if v > limit]
        checks.append(_check(
            cid, "numerical", "PASS" if not bad else "FAIL",
            "；".join(f"{n}: {v:.3e}" for n, v in values) + f"（阈值 {label}）",
        ))

    # Q-N1：只有时间推进的解才有 L2
    threshold("Q-N1", pick(SCOPE_TIME, "l2_rel_omega"), 1e-3, "1e-3",
              "本片没有时间推进解，L2 检查不适用")
    div = pick(SCOPE_TIME, "div_rel") + pick(SCOPE_INITIAL, "div_rel")
    threshold("Q-N2a", div, 1e-10, "1e-10", "没有数据声明散度检查，跳过")
    threshold("Q-N2b", pick(SCOPE_TIME, "energy_budget_rel"), 1e-4, "1e-4",
              "没有时间推进解，能量预算不适用")

    # Q-N3：快照是否落在整数帧上（直接查 |t·fps − round|
    off_rows = []
    fp = float(project.fps)
    for r in rows:
        if r["scope"] != SCOPE_TIME or not r["t"]:
            continue
        off = [t for t in r["t"] if abs(t * fp - round(t * fp)) > 1e-6]
        if off:
            off_rows.append(f"{r['file']}: {len(off)} 个")
    checks.append(_check(
        "Q-N3", "numerical", "PASS" if not off_rows else "FAIL",
        "所有快照都落在 {project.fps} fps 的整数帧上（|t·fps − round| < 1e-6）".format(project=project)
        if not off_rows else "未对齐：" + "，".join(off_rows),
    ))

    info = []
    for r in rows:
        info.append(f"{r['file']}({r['scope'] or '?'}, CFL {float(r['checks'].get('cfl_max', 0)):.3f})")
    checks.append(_check("Q-N4", "numerical", "PASS", "；".join(info)))


def _read_lumas(video: Path, wanted: set[int], fps: float) -> dict[int, "np.ndarray"]:
    """顺序解码一遍成片，取出 wanted 里那些帧号的灰度图（单次全片解码约 2–3 s）。"""
    import av
    import numpy as np

    out: dict[int, np.ndarray] = {}
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        for fr in c.decode(s):
            if fr.pts is None:
                continue
            idx = int(round(fr.pts * s.time_base * fps))
            if idx in wanted:
                out[idx] = fr.to_ndarray(format="gray").astype("float32")
                if len(out) == len(wanted):
                    break
    return out


def _ledger(project: Project, sequence: str, checks: list[dict],
            reader=None) -> None:
    """Q-A5：事件账本。两件事都要过——

    1. 计划帧 vs 实际帧：|actual − expected| ≤ 容差。注意 actual 来自渲染时钟，而时钟
       刚被 play_wait 拨到锚点上，所以这一项只抓得到「前面的动画拖过了锚点」。
    2. 像素证据：解码成片，锚点前 PIXEL_BEFORE 帧与锚点后 PIXEL_AFTER 帧必须有可见变化。
       这是唯一独立于计划的证据：画面在这一刻确实动了。
    两者都过才 PASS；账本缺失为 WARN（同步未被验证，不冒充通过）。

    只合并 storyboard 里仍然存在的 Sequence 的账本；删掉的 Sequence 留下的旧文件不进证据链。
    """
    reader = reader or _read_lumas
    video = project.build / ("final.mp4" if sequence == "film" else f"{sequence}.mp4")
    live = {s.id for s in project.board.sequences}
    offset = 0
    notes: list[str] = []
    if sequence == "film":
        names = sorted(live)
        files = [project.qa / f"events_{sid}.json" for sid in names]
        absent = [sid for sid, f in zip(names, files) if not f.exists()]
        if absent:
            notes.append(f"没有账本的 Sequence：{absent}")
    else:
        files = [project.qa / f"events_{sequence}.json"]
        spans = [s for s in plan(project.timing(), project.fps) if s.sequence == sequence]
        if spans:
            offset = spans[0].start_frame
    files = [f for f in files if f.exists()]
    stale = sorted(
        f.stem[len("events_"):] for f in project.qa.glob("events_*.json")
        if f.stem != "events_film" and f.stem[len("events_"):] not in live
    )
    if stale:
        notes.append(f"已忽略不属于本片的旧账本：{stale}")
    if not files:
        checks.append(_check("Q-A5", "audio", "WARN",
                             f"没有事件账本（同步未被验证）。{'；'.join(notes)}"))
        return
    events: list[dict] = []
    for f in files:
        try:
            events.extend(json.loads(f.read_text(encoding="utf-8")).get("events", []))
        except Exception as exc:  # noqa: BLE001
            checks.append(_check("Q-A5", "audio", "FAIL", f"{f.name} 读不出来：{exc}"))
            return
    if not events:
        checks.append(_check("Q-A5", "audio", "WARN", "账本是空的（同步未被验证）"))
        return

    # ---- 1. 计划帧 vs 实际帧 ----
    measured = [e for e in events if e.get("actual_frame") is not None]
    unmeasured = [e for e in events if e.get("actual_frame") is None]
    over = [e for e in measured
            if abs(int(e["actual_frame"]) - int(e["expected_frame"])) > LEDGER_TOLERANCE]
    worst = max((abs(int(e["actual_frame"]) - int(e["expected_frame"])) for e in measured),
                default=0)

    # ---- 2. 像素证据（解码成片）----
    still: list[str] = []
    undecoded: list[str] = []
    try:
        import numpy as np

        wanted: set[int] = set()
        for e in events:
            f = int(e["expected_frame"]) - offset
            wanted.update((f - PIXEL_BEFORE, f + PIXEL_AFTER))
        lumas = reader(video, wanted, project.fps)
        for e in events:
            f = int(e["expected_frame"]) - offset
            a, b = lumas.get(f - PIXEL_BEFORE), lumas.get(f + PIXEL_AFTER)
            if a is None or b is None or a.shape != b.shape:
                e["pixel_change"] = None
                undecoded.append(e["event_id"])
                continue
            delta = np.abs(b - a)
            e["pixel_change"] = round(float(delta.mean()), 4)
            e["pixel_changed_frac"] = round(float((delta > 12).mean()), 6)
            e["pixel_evidence"] = f"decoded final frames {f - PIXEL_BEFORE} vs {f + PIXEL_AFTER}"
            if e["pixel_change"] < PIXEL_MIN_MEAN and e["pixel_changed_frac"] < PIXEL_MIN_FRAC:
                still.append(e["event_id"])
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("Q-A5", "audio", "FAIL", f"成片解码失败，像素证据拿不到：{exc}"))
        return

    detail = (f"{len(events)} 条事件，计划/实际最大偏差 {worst} 帧（容差 {LEDGER_TOLERANCE}），"
              f"像素证据 {len(events) - len(still) - len(undecoded)}/{len(events)} 条有画面变化")
    if notes:
        detail += "；" + "；".join(notes)
    if over:
        status = "FAIL"
        detail += f"；{len(over)} 条超差，例如 {over[0]['event_id']}"
    elif still:
        status = "FAIL"
        detail += f"；这些锚点前后画面没有变化（事件没发生或记错了位置）：{still}"
    elif undecoded:
        status = "WARN"
        detail += f"；这些帧没解码出来：{undecoded}"
    elif unmeasured:
        status = "WARN"
        detail += f"；{len(unmeasured)} 条事件没测到实际帧"
    elif notes:
        status = "WARN"
    else:
        status = "PASS"
    checks.append(_check(
        "Q-A5", "audio", status, detail,
        events=len(events), worst=worst, still=still, unmeasured=len(unmeasured),
    ))
    if sequence == "film":
        # 合并账本带像素证据，dist 直接用它。单段 qa 不写这个文件，免得覆盖全片账本。
        merged = project.qa / "events_film.json"
        merged.write_text(json.dumps(
            {"events": events, "files": [f.name for f in files],
             "pixel_rule": {"before": PIXEL_BEFORE, "after": PIXEL_AFTER,
                            "min_mean": PIXEL_MIN_MEAN, "min_frac": PIXEL_MIN_FRAC}},
            ensure_ascii=False, indent=1), encoding="utf-8")


def _timing_notes(project: Project, sequence: str, checks: list[dict]) -> None:
    """Q-A6：渲染时记录的锚点未命中 / 段落轻微超时（场景自己写出来的证据）。"""
    misses, late = {}, {}
    for f in sorted(project.qa.glob("anchor_misses_*.json")):
        if sequence != "film" and f.name != f"anchor_misses_{sequence}.json":
            continue
        try:
            misses.update(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            pass
    for f in sorted(project.qa.glob("seconds_late_*.json")):
        if sequence != "film" and f.name != f"seconds_late_{sequence}.json":
            continue
        try:
            for row in json.loads(f.read_text(encoding="utf-8")):
                late.setdefault(row.get("beat", "?"), []).append(row.get("late_s"))
        except Exception:
            pass
    if not misses and not late:
        checks.append(_check("Q-A6", "audio", "PASS", "没有未命中的锚点，也没有段落超时"))
        return
    checks.append(_check(
        "Q-A6", "audio", "WARN",
        f"锚点未命中 {len(misses)} 处，段落轻微超时 {sum(len(v) for v in late.values())} 处（已由账本记录）",
        anchor_misses=misses, seconds_late=late,
    ))


def make(project: Project, sequence: str, times: tuple[float, ...] | None = None) -> dict:
    checks: list[dict] = []

    # ---- Q-M：数学 ------------------------------------------------------
    try:
        from . import claims as claims_mod
        from . import concepts as concepts_mod

        sb = project.board
        reg = claims_mod.load(project.claims_file)
        issues = reg.validate(strict=False)
        hard = [i for i in issues if i.level == "error"]
        checks.append(_check(
            "Q-M1", "math", "PASS" if not hard else "FAIL",
            f"{len(reg.claims)} 条断言，{len(hard)} 条错误、{len(issues) - len(hard)} 条提醒",
            issues=[{"level": i.level, "claim": i.claim, "message": i.msg} for i in issues],
        ))
        beat_issues = reg.check_beats(sb.beats)
        beat_hard = [i for i in beat_issues if i.level == "error"]
        checks.append(_check(
            "Q-M1b", "math", "PASS" if not beat_hard else "FAIL",
            f"旁白与断言的引用检查：{len(beat_hard)} 条错误",
            issues=[{"level": i.level, "claim": i.claim, "message": i.msg} for i in beat_issues],
        ))
        graph = concepts_mod.load(project.concepts_file)
        cissues = concepts_mod.check(graph, sb.beats)
        c_hard = [i for i in cissues if i.level == "error"]
        checks.append(_check(
            "Q-M2", "math", "PASS" if not c_hard else "FAIL",
            f"概念依赖 {len(graph)} 个，{len(c_hard)} 条错误",
            issues=[{"level": i.level, "concept": i.where, "message": i.msg} for i in cissues],
        ))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("Q-M1", "math", "FAIL", f"断言/概念校验无法执行：{exc}"))

    # ---- Q-N：数值 ------------------------------------------------------
    try:
        _numbers(project, checks)
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("Q-N0", "numerical", "FAIL", f"数据/报告不可用：{exc}"))

    # ---- Q-V：视觉 ------------------------------------------------------
    video = project.build / ("final.mp4" if sequence == "film" else f"{sequence}.mp4")
    times = tuple(times or DEFAULT_KEYFRAMES)
    kf_dir = project.qa / "keyframes"
    try:
        frames = keyframes(project, sequence, kf_dir, times=times)
        bg = project.palette["bg"].lstrip("#")
        bg_luma = (0.2126 * int(bg[0:2], 16) + 0.7152 * int(bg[2:4], 16) + 0.0722 * int(bg[4:6], 16))
        stats = {}
        bad = []
        for p in frames:
            ink, rng = _ink_stats(p, bg_luma)
            stats[p.name] = {"ink": ink, "range": rng}
            if ink < 0.004 or rng < 24:
                bad.append(p.name)
        checks.append(_check(
            "Q-V1", "visual", "PASS" if len(frames) == len(times) and not bad else "FAIL",
            f"关键帧 {len(frames)}/{len(times)}，有内容帧全部达标"
            if not bad else f"内容不足：{bad}",
            frames=[str(p) for p in frames], stats=stats,
        ))
        checks.append(_check(
            "Q-V2", "visual", "WARN",
            "自动只做空白/对比度预检；遮挡、溢出、错字需一人看全片并写入 review_notes.md",
        ))
        checks.append(_check(
            "Q-V3", "visual", "PASS" if (project.build / "audio" / f"{sequence}.srt").exists() else "FAIL",
            "字幕文件存在（固定色标 / 逐帧归一化的对照见关键帧）",
        ))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("Q-V1", "visual", "FAIL", f"抽帧失败：{exc}"))

    # ---- Q-A：同步与交付 ----------------------------------------------
    try:
        info = probe(video)
        planned_frames = sum(s.frames for s in plan(project.timing(), project.fps))
        got_frames = info.get("frames")
        checks.append(_check(
            "Q-A1", "audio", "PASS" if abs((got_frames or 0) - planned_frames) <= 2 else "FAIL",
            f"成片 {got_frames} 帧，计划 {planned_frames} 帧，差 {abs((got_frames or 0) - planned_frames)} 帧",
        ))
        fps = float(info.get("fps") or 0)
        res_ok = (int(info.get("width") or 0) == int(project.width)
                  and int(info.get("height") or 0) == int(project.height))
        checks.append(_check(
            "Q-A2", "audio",
            "PASS" if abs(fps - project.fps) < 0.01 and res_ok else "FAIL",
            f"fps={fps:g}（要求 {project.fps}），分辨率 {info.get('width')}×{info.get('height')}"
            f"（要求 {project.width}×{project.height}）",
        ))
        loud = loudness(video)
        lufs = float(loud.get("input_i", 9e9))
        tp = float(loud.get("input_tp", 0))
        checks.append(_check(
            "Q-A3", "audio", "PASS" if -17.0 <= lufs <= -15.0 and tp <= -1.5 else "WARN",
            f"响度 {lufs:.1f} LUFS（目标 -16 ±1），真峰 {tp:.1f} dBTP（≤ -1.5）",
        ))
        checks.append(_check(
            "Q-A4", "audio", "PASS" if info.get("audio") and info.get("audio_rate") == 48000 else "FAIL",
            f"音轨 {info.get('audio_rate')} Hz / {info.get('audio_channels')} 声道",
        ))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("Q-A1", "audio", "FAIL", f"成片不可读：{exc}"))

    _ledger(project, sequence, checks)
    _timing_notes(project, sequence, checks)

    total = len(checks)
    fails = [c for c in checks if c["status"] == "FAIL"]
    warns = [c for c in checks if c["status"] == "WARN"]
    report = {
        "sequence": sequence,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": {"total": total, "pass": total - len(fails) - len(warns),
                    "warn": len(warns), "fail": len(fails)},
        "verdict": "FAIL" if fails else "PASS",
        "checks": checks,
    }
    project.qa.mkdir(parents=True, exist_ok=True)
    (project.qa / f"qa_report_{sequence}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return report


def review_notes(project: Project, sequence: str) -> Path:
    p = project.qa / "review_notes.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(
            "# 人工复核清单（Q-V2）\n\n"
            "- [ ] 全片看一遍：无遮挡、无溢出、无错字\n"
            "- [ ] 每个 Sequence 开头/结尾：正负号、轴方向、极值位置与色标文字一致\n"
            "- [ ] 双面板段：左右是同一份数据、同一时刻，唯一变量是色标\n"
            "- [ ] 旁白与画面说同一件事，没有提前/滞后\n",
            encoding="utf-8",
        )
    return p
