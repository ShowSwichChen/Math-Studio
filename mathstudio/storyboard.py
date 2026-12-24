"""storyboard.md 解析：Chapter/Sequence/Beat 三级结构。

格式（缩进不敏感，只认行首标记）：

    # 影片标题
    audience: undergraduate

    ## sq_vorticity | 涡量与速度
    scene: ns_fields
    model: tg2d

    - b010 | 速度场与涡量同屏
      claims: NS-001, NS-002
      concepts: velocity-field, vorticity
      visual: V3
      intent: 对比方向与旋度
      narration: 先看速度场：箭头几乎不转向，但涡量已经集中在四个角。

同一 key 重复出现时按段落拼接（长旁白可以写成几行 `narration:`）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

TITLE_RE = re.compile(r"^#\s+(?P<title>.+?)\s*$")
SEQ_RE = re.compile(r"^##\s+(?P<id>\S+)\s*\|\s*(?P<title>.+?)\s*$")
BEAT_RE = re.compile(r"^\s*-\s+(?P<id>\S+)\s*\|\s*(?P<title>.+?)\s*$")
KV_RE = re.compile(r"^\s*(?P<key>[a-zA-Z_]+)\s*:\s*(?P<val>.*?)\s*$")

_LIST_KEYS = {"claims", "concepts", "sources"}
_TEXT_KEYS = {"narration", "intent", "note", "hedge", "takeaway", "controlled_variable"}
# 规格里叫 claim_refs / concept_refs，分镜文本里叫 claims / concepts，两个都收
_ALIAS = {"claim_refs": "claims", "concept_refs": "concepts", "viewer_takeaway": "takeaway"}


@dataclass
class Beat:
    id: str
    title: str
    narration: str = ""
    claims: list[str] = field(default_factory=list)
    concepts: list[str] = field(default_factory=list)
    visual: str = "V3"
    intent: str = ""
    hedge: str = ""
    takeaway: str = ""
    controlled_variable: str = ""
    pause: float = 0.0
    scene: str = ""
    sequence: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.narration.strip()


@dataclass
class Sequence:
    id: str
    title: str
    scene: str
    model: str = ""
    scene_class: str = ""
    beats: list[Beat] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def models(self) -> list[str]:
        """`model:` 可以写多个（逗号分隔）：场景读了哪几份数据，就写哪几个模型。

        例：`model: tg3d, cloud` —— 原始数据一份，预烘焙的点云序列一份。少写一个，
        那份数据就不会随 `data` 重建，也不在渲染缓存的依赖里。
        """
        return _split_list(self.model)


@dataclass
class Storyboard:
    title: str
    sequences: list[Sequence] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def beats(self) -> list[Beat]:
        return [b for s in self.sequences for b in s.beats]

    def beat(self, bid: str) -> Beat:
        for b in self.beats:
            if b.id == bid:
                return b
        raise KeyError(f"storyboard 里没有 beat {bid}")

    def sequence(self, sid: str) -> Sequence:
        for s in self.sequences:
            if s.id == sid:
                return s
        raise KeyError(f"storyboard 里没有 sequence {sid}")

    def beat_ids(self) -> list[str]:
        return [b.id for b in self.beats]

    def model(self, sid: str) -> str:
        return self.sequence(sid).model or ""

    def models(self, sid: str) -> list[str]:
        return self.sequence(sid).models

    def sequence_of(self, bid: str) -> Sequence:
        for s in self.sequences:
            if any(b.id == bid for b in s.beats):
                return s
        raise KeyError(f"storyboard 里没有 beat {bid}")


def _split_list(v: str) -> list[str]:
    return [x.strip() for x in re.split(r"[,，]", v) if x.strip()]


def parse(path: str | Path) -> Storyboard:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"找不到 storyboard：{p}")
    sb = Storyboard(title=p.stem)
    seq: Sequence | None = None
    beat: Beat | None = None

    def put(target, key: str, val: str) -> None:
        key = _ALIAS.get(key, key)
        if key in _LIST_KEYS:
            items = _split_list(val)
            old = getattr(target, key, None)
            if isinstance(old, list):
                old.extend(items)
            else:
                setattr(target, key, items)
        elif key == "pause":
            try:
                target.pause = float(val)
            except (TypeError, ValueError):
                pass
        elif key in _TEXT_KEYS:
            old = getattr(target, key, "")
            setattr(target, key, (old + val) if old else val)
        else:
            setattr(target, key, val)

    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.lstrip().startswith(">"):
            continue
        m = TITLE_RE.match(line)
        if m:
            sb.title = m.group("title")
            continue
        m = SEQ_RE.match(line)
        if m:
            seq = Sequence(id=m.group("id"), title=m.group("title"), scene=m.group("id"))
            sb.sequences.append(seq)
            beat = None
            continue
        m = BEAT_RE.match(line)
        if m:
            if seq is None:
                raise SystemExit(f"beat {m.group('id')} 出现在任何 sequence 之前")
            beat = Beat(id=m.group("id"), title=m.group("title"))
            seq.beats.append(beat)
            continue
        m = KV_RE.match(line)
        if not m:
            continue
        key, val = m.group("key"), m.group("val")
        if beat is not None:
            put(beat, key, val)
        elif seq is not None:
            put(seq, key, val)
        else:
            put(sb, key, val)
    for s in sb.sequences:
        for b in s.beats:
            b.scene = b.scene or s.scene
    return sb


def render_md(sb: Storyboard) -> str:
    """回写（用于展示/快照，不参与解析）。"""
    out = [f"# {sb.title}", ""]
    for k, v in sb.meta.items():
        out.append(f"{k}: {v}")
    if sb.meta:
        out.append("")
    for s in sb.sequences:
        out.append(f"## {s.id} | {s.title}")
        out.append(f"scene: {s.scene}")
        if s.scene_class:
            out.append(f"scene_class: {s.scene_class}")
        if s.model:
            out.append(f"model: {s.model}")
        out.append("")
        for b in s.beats:
            out.append(f"- {b.id} | {b.title}")
            if b.claims:
                out.append(f"  claims: {', '.join(b.claims)}")
            if b.concepts:
                out.append(f"  concepts: {', '.join(b.concepts)}")
            out.append(f"  visual: {b.visual}")
            if b.intent:
                out.append(f"  intent: {b.intent}")
            out.append(f"  narration: {b.text}")
            out.append("")
    return "\n".join(out)
