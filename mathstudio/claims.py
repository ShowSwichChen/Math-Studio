"""断言登记：把四件事分开——数学上是什么、知识状态、本项目的审校状态、证据。

MVP 规格 3.1：Schema 只能校验结构与一致性，不能自动证明定理。所以这里
只做「能不能放行」和「有没有话说满」，不做数学判断。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

KINDS = (
    "definition",
    "theorem",
    "lemma",
    "proposition",
    "corollary",
    "conjecture",
    "heuristic",
    "numerical_evidence",
    "analogy",
    "toy_model",
    "open_problem",
)
EPI = ("established", "open", "refuted", "conditional", "not_applicable")
REVIEW = ("pending", "verified", "rejected")
EV = ("pending", "passed", "failed", "not_applicable")
_EVIDENCE_KEYS = ("literature", "symbolic", "numerical")

# 每种断言类型允许的知识状态。不是数学定义，是防「把猜想写成定理」。
ALLOWED_EPI = {
    "definition": {"established"},
    "theorem": {"established", "conditional"},
    "lemma": {"established", "conditional"},
    "proposition": {"established", "conditional"},
    "corollary": {"established", "conditional"},
    "conjecture": {"open", "refuted", "established"},
    "heuristic": {"open", "conditional"},
    "numerical_evidence": {"not_applicable", "open"},
    "analogy": {"not_applicable"},
    "toy_model": {"not_applicable"},
    "open_problem": {"open", "refuted"},
}
# 这些类型说的是「我们相信/看到」，旁白里必须有限定词，否则就是话术
SOFT_KINDS = {"conjecture", "heuristic", "numerical_evidence", "analogy", "toy_model", "open_problem"}
CORE_KINDS = {"definition", "theorem", "lemma", "proposition", "corollary"}

HEDGE_WORDS = (
    "推测", "猜想", "尚未", "未证明", "证据", "类比", "近似",
    "模型", "数值", "似乎", "可能", "看起来", "启发", "玩具", "实验", "示意",
)


@dataclass
class Claim:
    id: str
    statement: str = ""
    kind: str = "theorem"
    epistemic_status: str = "established"
    review_status: str = "pending"
    assumptions: list[str] = field(default_factory=list)
    source_refs: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)  # {literature|symbolic|numerical: {state, refs, reason}}
    derivation: str = ""  # 自证脚本（evidence.symbolic 的 refs 也可指向它）
    used_in: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def soft(self) -> bool:
        return self.kind in SOFT_KINDS

    @property
    def core(self) -> bool:
        return self.kind in CORE_KINDS

    def ev(self, key: str) -> dict:
        v = self.evidence.get(key)
        if isinstance(v, str):
            v = {"state": v}
        return v or {}

    def short(self) -> str:
        return f"{self.id} [{self.kind}/{self.epistemic_status}/{self.review_status}]"


@dataclass
class Issue:
    level: str  # error / warn / info
    claim: str
    msg: str

    def __str__(self) -> str:
        mark = {"error": "✗", "warn": "!", "info": "·"}[self.level]
        return f"{mark} {self.claim}: {self.msg}"


@dataclass
class Registry:
    claims: dict[str, Claim] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.claims)

    def __iter__(self):
        return iter(self.claims.values())

    def get(self, cid: str) -> Claim:
        return self.claims[cid]

    def add_used(self, cid: str, where: str) -> None:
        if cid in self.claims and where not in self.claims[cid].used_in:
            self.claims[cid].used_in.append(where)

    # ------------------------------------------------------------------ 校验
    def validate(self, strict: bool = False) -> list[Issue]:
        out: list[Issue] = []
        for c in self.claims.values():
            if c.kind not in KINDS:
                out.append(Issue("error", c.id, f"kind 非法：{c.kind}"))
            if c.epistemic_status not in EPI:
                out.append(Issue("error", c.id, f"epistemic_status 非法：{c.epistemic_status}"))
            if c.review_status not in REVIEW:
                out.append(Issue("error", c.id, f"review_status 非法：{c.review_status}"))
            allowed = ALLOWED_EPI.get(c.kind)
            if allowed and c.epistemic_status in EPI and c.epistemic_status not in allowed:
                out.append(
                    Issue("error", c.id, f"{c.kind} 不能是 {c.epistemic_status}（允许：{'/'.join(sorted(allowed))}）")
                )
            for key in _EVIDENCE_KEYS:
                ev = c.ev(key)
                state = ev.get("state", "pending")
                if state not in EV:
                    out.append(Issue("error", c.id, f"evidence.{key}.state 非法：{state}"))
                if state == "passed" and not ev.get("refs"):
                    out.append(Issue("error", c.id, f"evidence.{key}=passed 但没有可定位证据"))
                if state == "not_applicable" and not ev.get("reason"):
                    out.append(Issue("warn", c.id, f"evidence.{key}=not_applicable 但未给理由"))
            if not c.source_refs and c.review_status != "pending":
                out.append(Issue("error", c.id, "非 pending 的断言必须给出 source_refs 或 derivation"))
            if not c.source_refs and not c.derivation and c.review_status == "pending":
                out.append(Issue("info", c.id, "尚无来源/自证：交付前必须补齐"))
            if c.review_status == "verified":
                passed = [k for k in _EVIDENCE_KEYS if c.ev(k).get("state") == "passed"]
                failed = [k for k in _EVIDENCE_KEYS if c.ev(k).get("state") == "failed"]
                if not passed:
                    out.append(Issue("error", c.id, "标记 verified，但三类证据都没有 passed"))
                if failed:
                    out.append(Issue("error", c.id, f"标记 verified，但以下证据失败：{', '.join(failed)}"))
                if not (c.source_refs or c.derivation):
                    out.append(Issue("error", c.id, "标记 verified，但既无 source_refs 也无 derivation"))
            if c.core and c.review_status == "pending":
                out.append(Issue(
                    "error" if strict else "warn", c.id,
                    "正式交付禁止未审的核心断言" if strict else "核心断言仍在 pending（交付前需审核）",
                ))
        return out

    def check_beats(self, beats) -> list[Issue]:
        """断言的引用、限定词、悬空引用。beats 是 storyboard.Beat 列表。"""
        out: list[Issue] = []
        for b in beats:
            for cid in b.claims:
                c = self.claims.get(cid)
                if c is None:
                    out.append(Issue("error", b.id, f"引用了未登记的断言 {cid}"))
                    continue
                self.add_used(cid, b.id)
                if c.review_status == "rejected":
                    out.append(Issue("error", b.id, f"引用了被否的断言 {cid}"))
                if c.soft:
                    text = (b.narration + " " + b.hedge + " " + b.takeaway)
                    if not any(w in text for w in HEDGE_WORDS):
                        out.append(Issue("error", b.id, f"{cid} 是 {c.kind}，旁白/标注必须有明确限定（如「数值证据」「示意」）"))
            if b.claims and not any(cid in self.claims for cid in b.claims):
                out.append(Issue("warn", b.id, "所有 claim_refs 都指向未登记断言"))
            if not b.intent and not b.takeaway:
                out.append(Issue("warn", b.id, "没有 intent 或 viewer_takeaway：观众不知道该看懂什么"))
        for c in self.claims.values():
            if not c.used_in:
                out.append(Issue("info", c.id, "没有被任何 beat 引用"))
            if c.review_status == "pending":
                out.append(Issue("info", c.id, "review_status=pending"))
        return out

    # ------------------------------------------------------------------ 导出
    def to_qa(self) -> list[dict]:
        return [
            {
                "id": c.id,
                "kind": c.kind,
                "epistemic_status": c.epistemic_status,
                "review_status": c.review_status,
                "statement": c.statement,
                "assumptions": c.assumptions,
                "sources": c.source_refs,
                "derivation": c.derivation,
                "evidence": {k: c.ev(k) for k in _EVIDENCE_KEYS},
                "used_in": c.used_in,
            }
            for c in self.claims.values()
        ]


def _claim_from(item: dict) -> Claim:
    ev = {}
    raw_ev = item.get("evidence") or {}
    for key in _EVIDENCE_KEYS:
        v = raw_ev.get(key)
        if v is None:
            ev[key] = {"state": "pending"}
        elif isinstance(v, str):
            ev[key] = {"state": v}
        else:
            ev[key] = dict(v)
    return Claim(
        id=str(item.get("id", "")).strip(),
        statement=str(item.get("statement", "")).strip(),
        kind=str(item.get("kind", "theorem")).strip(),
        epistemic_status=str(item.get("epistemic_status", "established")).strip(),
        review_status=str(item.get("review_status", "pending")).strip(),
        assumptions=[str(a) for a in (item.get("assumptions") or [])],
        source_refs=[str(s) for s in (item.get("source_refs") or [])],
        evidence=ev,
        derivation=str(item.get("derivation", "")).strip(),
        note=str(item.get("note", "")).strip(),
    )


def load(path: str | Path) -> Registry:
    p = Path(path)
    if not p.exists():
        return Registry({})
    import yaml

    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or []
    if isinstance(raw, dict):
        raw = raw.get("claims") or []
    reg = Registry({})
    for item in raw:
        if not isinstance(item, dict):
            continue
        c = _claim_from(item)
        if not c.id:
            continue
        if c.id in reg.claims:
            raise SystemExit(f"claims 重复 ID：{c.id}")
        reg.claims[c.id] = c
    return reg


def save(reg: Registry, path: str | Path) -> None:
    import yaml

    data = [
        {
            "id": c.id,
            "kind": c.kind,
            "epistemic_status": c.epistemic_status,
            "review_status": c.review_status,
            "statement": c.statement,
            "assumptions": c.assumptions,
            "source_refs": c.source_refs,
            "derivation": c.derivation,
            "evidence": {k: c.ev(k) for k in _EVIDENCE_KEYS},
            "used_in": c.used_in,
            "note": c.note,
        }
        for c in reg.claims.values()
    ]
    Path(path).write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
