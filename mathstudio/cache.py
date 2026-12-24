"""内容哈希缓存：按依赖内容而不是 mtime 判断要不要重做。

每个产物（音频、数据、分片）带一个 sidecar 记录依赖哈希：
改一个字 → 该 beat 的音频与分片失效；改无关场景 → 其他分片不动。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def digest(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(repr(p).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def file_digest(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        return "missing"
    return hashlib.sha1(p.read_bytes()).hexdigest()[:16]


def sidecar(path: str | Path) -> Path:
    return Path(str(path) + ".deps.json")


def is_fresh(path: str | Path, deps: dict, key: str = "deps") -> bool:
    p = Path(path)
    s = sidecar(p)
    if not p.exists() or not s.exists():
        return False
    try:
        old = json.loads(s.read_text(encoding="utf-8"))
    except Exception:
        return False
    return old.get(key) == deps


def mark(path: str | Path, deps: dict, extra: dict | None = None) -> None:
    rec = {"deps": deps}
    if extra:
        rec.update(extra)
    sidecar(path).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")


def read(path: str | Path) -> dict:
    s = sidecar(path)
    if not s.exists():
        return {}
    try:
        return json.loads(s.read_text(encoding="utf-8"))
    except Exception:
        return {}
