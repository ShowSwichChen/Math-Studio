"""命令行入口：python -m mathstudio <命令> [项目]

命令：
  doctor                      环境自检
  plan                        打印整数帧时间轴（不渲染）
  claims [--strict]           断言表校验
  concepts                    概念依赖校验
  data                        跑所有带 model 的 Sequence 的数值模型，写 build/data/*
  tts [--only b010,...]       配音与词级时间轴，写 build/timing.json
  render [--preset sketch]    渲染 Sequence → build/clips/
  snap [--times|--events]     场景直接输出 PNG（不生成视频，默认末帧）
  compose                     合成音视频与字幕 → build/<seq>.mp4
  stills [--times 0,3,6]      从成片抽帧（默认全片）
  qa                          四类质检 → build/qa/qa_report_<seq>.json
  dist                        把成片与证据装进 dist/<project>/
  build                       按顺序全跑：claims --strict → concepts → data → tts → render → compose → qa → dist
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import claims as claims_mod
from . import compose as compose_mod
from . import concepts as concepts_mod
from . import models, qa as qa_mod, render as render_mod, snap as snap_mod
from . import toolchain, tts as tts_mod
from .config import Project
from .timeline import plan


def _project(arg: str) -> Project:
    p = Project.open(arg)
    voice = (p.cfg.get("local_voice") or {}).get("engine", p.voice)
    print(f"· 项目 {p.dir.name}  [{p.fps} fps, {p.width}×{p.height}, voice={voice}]")
    return p


def cmd_doctor(_: argparse.Namespace) -> int:
    rows = toolchain.check()
    width = max(len(name) for name, _, _ in rows) + 2
    bad = 0
    for name, ok, detail in rows:
        mark = "✓" if ok else "✗"
        bad += 0 if ok else 1
        print(f"{mark} {name:<{width}}{detail}")
    print()
    if bad:
        print(f"{bad} 项未通过。")
        return 1
    print("全部通过。")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    p = _project(args.project)
    spans = plan(p.timing(), p.fps)
    print(f"{'beat':<8}{'frames':>8}{'start':>8}{'end':>8}  span(s)")
    for s in spans:
        print(f"{s.beat:<8}{s.frames:>8}{s.start_frame:>8}{s.end_frame:>8}  {float(s.seconds):.3f}")
    print(f"{'total':<8}{sum(s.frames for s in spans):>8}{'':>8}{'':>8}  "
          f"{sum(float(s.seconds) for s in spans):.3f}")
    return 0


def cmd_claims(args: argparse.Namespace) -> int:
    p = _project(args.project)
    reg = claims_mod.load(p.claims_file)
    issues = reg.validate(strict=args.strict)
    for i in issues:
        print(f"[{i.level}] {i.claim or '-':<12} {i.msg}")
    hard = sum(1 for i in issues if i.level == "error")
    print(f"\n{len(reg.claims)} 条断言，{hard} 条错误，{len(issues) - hard} 条提醒")
    return 1 if hard else 0


def cmd_concepts(args: argparse.Namespace) -> int:
    p = _project(args.project)
    graph = concepts_mod.load(p.concepts_file)
    issues = concepts_mod.check(graph, p.board.beats)
    for i in issues:
        print(f"[{i.level}] {i.where:<20} {i.msg}")
    print(f"\n{len(graph)} 个概念，前序：{concepts_mod.topo_order(graph)}")
    return 1 if any(i.level == "error" for i in issues) else 0


def cmd_data(args: argparse.Namespace) -> int:
    p = _project(args.project)
    if args.sequence:
        seqs = [args.sequence]
    else:
        seqs = [s.id for s in p.board.sequences if s.model]
        if not seqs:
            raise SystemExit("项目里没有任何 Sequence 声明了 model:")
    done: set[str] = set()
    for seq in seqs:
        model_ids = p.board.models(seq)
        print(f"· sequence {seq} → 模型 {', '.join(model_ids) or '(无)'}")
        for model in model_ids:
            if model in done:
                continue
            done.add(model)
            fn = models.REGISTRY.get(model)
            if fn is None:
                raise SystemExit(f"没有模型 {model}（已注册：{sorted(models.REGISTRY)}）")
            res = fn(p)
            if isinstance(res, dict):
                meta = res
            elif isinstance(res, (str, Path)):
                # 模型的 build() 可能只返回 npz 路径；meta 与它同 stem
                meta = json.loads(Path(res).with_suffix(".meta.json").read_text(encoding="utf-8"))
            else:
                cand = sorted(p.data.glob("*.meta.json"), key=lambda x: x.stat().st_mtime)
                meta = json.loads(cand[-1].read_text(encoding="utf-8")) if cand else {}
            meta = meta or {}
            where = Path(res) if isinstance(res, (str, Path)) else p.data / f"{model}.npz"
            if not where.exists() and where.with_suffix(".npz").exists():
                where = where.with_suffix(".npz")
            if "outputs" in meta:
                where = p.dir / meta["outputs"][0]
            cached = meta.get("checks", {}).get("cached")
            print(f"· 数据 → {where}" + ("（缓存命中）" if cached else ""))
            for k, v in meta.get("checks", {}).items():
                if k != "cached":
                    print(f"  {k}: {v}")
    return 0


def cmd_tts(args: argparse.Namespace) -> int:
    p = _project(args.project)
    only = [b.strip() for b in (args.only or "").split(",") if b.strip()]
    meta = tts_mod.make(p, p.board, force=args.force, only=only)
    tot = meta["total_seconds"]
    print(f"· 配音完成：{len(meta['beats'])} 段 / {tot:.3f}s / {meta['total_frames']} 帧")
    rows = meta["beats"].values() if isinstance(meta["beats"], dict) else meta["beats"]
    for b in rows:
        print(f"  {b['beat']:<6} {b['duration']:>6.2f}s  {b['align']:<12} {len(b['words']) if isinstance(b['words'], list) else b['words']:>4} 词")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    p = _project(args.project)
    if args.sequence:
        out = render_mod.make(p, args.sequence, preset=args.preset, force=args.force)
        print(f"· 分片 → {out['output']}" if out.get("output") else "· 已是最新")
        return 0
    from . import bench as bench_mod
    print(bench_mod.report(p, args.preset))
    rows = render_mod.make_all(p, preset=args.preset, force=args.force,
                               jobs=getattr(args, "jobs", 0))
    for r in rows:
        state = "已是最新（缓存命中）" if r.get("status") == "skipped" else (r.get("output") or "")
        print(f"· {r['sequence']:<10} {state}")
    return 0


def cmd_compose(args: argparse.Namespace) -> int:
    p = _project(args.project)
    m = compose_mod.make(p, args.sequence) if args.sequence else compose_mod.make_film(p)
    if m.get("cached"):
        return 0
    print(f"· 成片 → {m['output']}")
    print(f"  {m['frames']} 帧 / {m['duration']:.3f}s（计划 {m['planned_duration']:.3f}s）"
          f"，字幕 {m['subtitles']} 条，响度 {m['audio_lufs']} LUFS")
    return 0


def cmd_snap(args: argparse.Namespace) -> int:
    p = _project(args.project)
    seq = args.sequence
    if not seq:
        seqs = [s.id for s in p.board.sequences]
        if len(seqs) != 1:
            raise SystemExit(f"单帧直出需要 --sequence；可选：{seqs}")
        seq = seqs[0]
    try:
        rows = snap_mod.make(p, seq, times=args.times, events=args.events, preset=args.preset)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    for row in rows:
        when = "末帧" if row["seconds"] is None else f"t={row['seconds']:.3f}s"
        print(f"· {row['sequence']:<10} {when:<14} {row['output']}")
    return 0


def cmd_stills(args: argparse.Namespace) -> int:
    p = _project(args.project)
    # 多段项目默认抽全片；要看单段就显式 --sequence
    seq = args.sequence or "film"
    times = [float(t) for t in (args.times or "0,3,6").split(",")]
    frames = qa_mod.keyframes(p, seq, p.qa / "stills", times=tuple(times))
    for f in frames:
        print(f)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from . import bench as bench_mod

    p = _project(args.project)
    presets = [x.strip() for x in args.presets.split(",") if x.strip()]
    print(f"· 基准：{', '.join(presets)}（合成场景 180 帧，含启动与编码开销）")
    bench_mod.measure(p, presets=presets, force=args.force)
    print(bench_mod.report(p, presets[-1]))
    return 0


def cmd_qa(args: argparse.Namespace) -> int:
    p = _project(args.project)
    seq = args.sequence or "film"
    report = qa_mod.make_film(p) if seq == "film" else qa_mod.make(p, seq)
    for c in report["checks"]:
        print(f"[{c['status']:<4}] {c['id']:<6} {c['detail']}")
    qa_mod.review_notes(p, seq)
    print(f"\n{report['verdict']}：{report['summary']}")
    return 0 if report["verdict"] == "PASS" else 1


def cmd_dist(args: argparse.Namespace) -> int:
    p = _project(args.project)
    seq = args.sequence or "film"
    out = p.dist
    out.mkdir(parents=True, exist_ok=True)
    video = p.build / ("final.mp4" if seq == "film" else f"{seq}.mp4")
    if not video.exists():
        raise SystemExit("还没成片，先跑 compose")
    shutil.copy2(video, out / "final.mp4")
    srt = p.build / "audio" / (("film.srt") if seq == "film" else f"{seq}.srt")
    if srt.exists():
        shutil.copy2(srt, out / "subtitles.srt")

    events = p.qa / ("events_film.json" if seq == "film" else f"events_{seq}.json")
    if not events.exists() and seq == "film":
        # 兼容：qa 还没跑过合并，就自己并一份
        merged = {"events": [], "files": []}
        for f in sorted(p.qa.glob("events_*.json")):
            try:
                merged["events"].extend(json.loads(f.read_text(encoding="utf-8")).get("events", []))
                merged["files"].append(f.name)
            except Exception:
                pass
        p.qa.mkdir(parents=True, exist_ok=True)
        p.qa.joinpath("events_film.json").write_text(
            json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
        events = p.qa / "events_film.json"
    if events.exists():
        shutil.copy2(events, out / "events.json")
    report = p.qa / f"qa_report_{seq}.json"
    if report.exists():
        shutil.copy2(report, out / "qa_report.json")
    # 所有数值数据都进证据链，不只第一份
    datasets = sorted(p.data.glob("*.npz"))
    if datasets:
        shutil.copy2(datasets[0], out / "data.npz")
        metas: dict[str, dict] = {}
        for ds in datasets:
            shutil.copy2(ds, out / f"data_{ds.stem}.npz")
            meta = ds.with_suffix(".meta.json")
            if meta.exists():
                shutil.copy2(meta, out / f"data_{ds.stem}_meta.json")
                try:
                    metas[ds.stem] = json.loads(meta.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    metas[ds.stem] = {"error": "meta 读不出来"}
        first_meta = datasets[0].with_suffix(".meta.json")
        if first_meta.exists():
            # numerical_report.json = 第一份数据的 meta（claims.yaml 里 numerical_report.json#key
            # 的引用仍有效）+ datasets：所有数据的 meta，多模型项目不再只有第一份
            report = dict(metas.get(datasets[0].stem, {}))
            report["datasets"] = metas
            text = json.dumps(report, ensure_ascii=False, indent=1)
            for name in ("numerical_report.json", "data_manifest.json"):
                (out / name).write_text(text, encoding="utf-8")
    notes = p.qa / "review_notes.md"
    if notes.exists():
        shutil.copy2(notes, out / "review_notes.md")
    kf = p.qa / "keyframes"
    if kf.exists():
        (out / "keyframes").mkdir(exist_ok=True)
        for f in sorted(kf.glob("*.jpg")):
            shutil.copy2(f, out / "keyframes" / f.name)

    build_manifest = {
        "project": p.dir.name,
        "sequence": seq,
        "fps": p.fps,
        "resolution": [p.width, p.height],
        "model": "all" if seq == "film" else ", ".join(p.board.models(seq)),
        "voice": p.voice,
        "files": sorted(x.name for x in out.iterdir()),
    }
    (out / "build_manifest.json").write_text(
        json.dumps(build_manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    p = Project.open(args.project)
    seq = getattr(args, "sequence", None)

    # 硬规矩 1：断言先于画面。校验秒级完成，不要等渲染几十分钟才 FAIL。
    print(f"· 项目 {p.dir.name}")
    print("=== 前置校验 ===")
    reg = claims_mod.load(p.claims_file)
    issues = reg.validate(strict=True)
    hard = [i for i in issues if i.level == "error"]
    print(f"  断言 {len(reg.claims)} 条，{len(hard)} 条错误")
    if hard:
        for i in hard:
            print(f"  [error] {i.claim or '-':<14}{i.msg}")
        return 1
    graph = concepts_mod.load(p.concepts_file)
    cissues = concepts_mod.check(graph, p.board.beats)
    c_hard = [i for i in cissues if i.level == "error"]
    print(f"  概念 {len(graph)} 个，{len(c_hard)} 条错误")
    if c_hard:
        for i in c_hard:
            print(f"  [error] {i.where:<20}{i.msg}")
        return 1

    steps = []
    # 没有 Sequence 声明 model: 的影片（拓扑/示意类）没有数值对象，
    # cmd_data 会直接 SystemExit——这里必须跳过，而不是让全流程死在第 1 步。
    if any(s.model for s in p.board.sequences):
        steps.append(("data", lambda: cmd_data(argparse.Namespace(project=args.project, sequence=seq))))
    else:
        print("  没有 Sequence 声明 model:，跳过 data（本片无数值对象）")
    steps += [
        ("tts", lambda: cmd_tts(argparse.Namespace(project=args.project, only=None, force=False))),
        ("render", lambda: cmd_render(argparse.Namespace(
            project=args.project, sequence=seq, preset=args.preset, force=False,
            jobs=getattr(args, "jobs", 0)))),
        ("compose", lambda: cmd_compose(argparse.Namespace(project=args.project, sequence=seq))),
        ("qa", lambda: cmd_qa(argparse.Namespace(project=args.project, sequence=seq))),
    ]
    for name, fn in steps:
        print(f"\n=== {name} ===")
        rc = fn()
        if rc != 0:
            print(f"× 步骤 {name} 失败（exit {rc}）")
            return rc
    rc = cmd_dist(argparse.Namespace(project=args.project, sequence=seq))
    print(f"\n=== dist ===\n{rc and '失败' or '完成'}  {p.dist}")
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mathstudio")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def parser(name: str, help_: str, seq: bool = True):
        p = sub.add_parser(name, help=help_)
        p.add_argument("project", nargs="?", default="projects/taylor_green")
        if seq:
            p.add_argument("--sequence", default=None)
        return p

    def add(name: str, fn, help_: str, seq: bool = True) -> None:
        parser(name, help_, seq).set_defaults(func=fn)

    add("doctor", cmd_doctor, "环境自检", seq=False)
    add("plan", cmd_plan, "打印整数帧时间轴")
    p = parser("claims", "断言表校验", seq=False)
    p.add_argument("--strict", action="store_true")
    p.set_defaults(func=cmd_claims)
    add("concepts", cmd_concepts, "概念依赖校验")
    add("data", cmd_data, "跑数值模型")
    p = parser("tts", "配音与词级时间轴", seq=False)
    p.add_argument("--only", default=None, help="只重做这些 beat，逗号分隔")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_tts)
    p = parser("render", "渲染 Sequence")
    p.add_argument("--preset", default="production", choices=sorted(render_mod.PRESETS))
    p.add_argument("--jobs", type=int, default=0, help="并发进程数（默认 min(4, CPU 核数)）")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_render)
    p = parser("snap", "场景直接输出单帧 PNG")
    p.add_argument("--times", default=None, help="Sequence 本地秒，逗号分隔；默认末帧")
    p.add_argument("--events", default=None, help="事件账本里的 event_id，逗号分隔")
    p.add_argument("--preset", default="sketch", choices=sorted(render_mod.PRESETS))
    p.set_defaults(func=cmd_snap)
    add("compose", cmd_compose, "合成音视频与字幕")
    p = parser("stills", "从成片抽帧")
    p.add_argument("--times", default="0,3,6")
    p.set_defaults(func=cmd_stills)
    p = parser("bench", "实测渲染帧率（生成 ETA 与并发建议）", seq=False)
    p.add_argument("--presets", default="preview,production")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_bench)
    add("qa", cmd_qa, "四类质检")
    add("dist", cmd_dist, "装进 dist/")
    p = parser("build", "全流程")
    p.add_argument("--preset", default="production", choices=sorted(render_mod.PRESETS))
    p.add_argument("--jobs", type=int, default=0, help="渲染并发进程数")
    p.set_defaults(func=cmd_build)

    args = ap.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
