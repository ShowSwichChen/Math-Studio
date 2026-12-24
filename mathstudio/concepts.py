"""concepts.yaml：概念依赖图。

    - id: vorticity
      name: 涡量
      requires: [velocity-field]
      domain: pde

用途：讲一个概念之前，它的先修概念必须在更早的 beat 里出现过（或者这个 beat 自己交代）。
这条检查抓的是"讲佩雷尔曼的熵，但观众还不知道什么是度量"这类跳步。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Concept:
    id: str
    name: str = ""
    requires: list[str] = field(default_factory=list)
    domain: str = ""


@dataclass
class Issue:
    level: str
    where: str
    msg: str


def load(path: str | Path) -> dict[str, Concept]:
    p = Path(path)
    if not p.exists():
        return {}
    import yaml

    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or []
    if isinstance(raw, dict) and "concepts" in raw:
        raw = raw["concepts"]
    out: dict[str, Concept] = {}
    for item in raw:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        c = Concept(
            id=str(item["id"]).strip(),
            name=str(item.get("name", "")).strip(),
            requires=[str(x) for x in (item.get("requires") or [])],
            domain=str(item.get("domain", "")).strip(),
        )
        out[c.id] = c
    return out


def cycles(graph: dict[str, Concept]) -> list[list[str]]:
    """返回依赖环（每个环只报一次）。"""
    seen: set[str] = set()
    stack: list[str] = []
    out: list[list[str]] = []

    def dfs(n: str) -> None:
        if n in stack:
            i = stack.index(n)
            out.append(stack[i:] + [n])
            return
        if n in seen or n not in graph:
            return
        seen.add(n)
        stack.append(n)
        for m in graph[n].requires:
            dfs(m)
        stack.pop()

    for n in list(graph):
        dfs(n)
    return out


def topo_order(graph: dict[str, Concept]) -> list[str]:
    order: list[str] = []
    done: set[str] = set()

    def visit(n: str) -> None:
        if n in done or n not in graph:
            return
        done.add(n)
        for m in graph[n].requires:
            visit(m)
        order.append(n)

    for n in graph:
        visit(n)
    return order


def check(graph: dict[str, Concept], beats) -> list[Issue]:
    """依赖完整性 + 先修顺序。"""
    issues: list[Issue] = []
    for c in graph.values():
        for r in c.requires:
            if r not in graph:
                issues.append(Issue("error", c.id, f"requires 了未定义的概念 {r}"))
    for cyc in cycles(graph):
        issues.append(Issue("error", "concepts", "依赖环：" + " → ".join(cyc)))

    # 概念第一次出现在哪个 beat
    first: dict[str, int] = {}
    for i, b in enumerate(beats):
        for cid in b.concepts:
            if cid not in graph:
                issues.append(Issue("error", b.id, f"引用了未定义的概念 {cid}"))
                continue
            first.setdefault(cid, i)
    for i, b in enumerate(beats):
        for cid in b.concepts:
            c = graph.get(cid)
            if c is None:
                continue
            for r in c.requires:
                j = first.get(r)
                if j is None:
                    issues.append(
                        Issue("warn", b.id, f"{cid} 的先修概念 {r}（{graph[r].name if r in graph else r}）全片没交代")
                    )
                elif j > i:
                    issues.append(
                        Issue("error", b.id, f"{cid} 用了先修概念 {r}，但它直到后面的 beat 才出现")
                    )
    return issues


def summary(graph: dict[str, Concept], beats) -> dict:
    used = {c for b in beats for c in b.concepts}
    return {
        "defined": len(graph),
        "used": len(used & set(graph)),
        "order": topo_order(graph),
        "unused": sorted(set(graph) - used),
        "domains": sorted({c.domain for c in graph.values() if c.domain}),
    }
