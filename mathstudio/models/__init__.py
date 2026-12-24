"""数学模型注册表：`python -m mathstudio data` 跑 storyboard 里 Sequence 声明的模型。

模型的返回值是一份 meta dict，写明这份数据是什么、怎么来的、可信到什么程度；其中
`inputs` / `outputs` / `params` 会被 render 用来判断分片是否还新鲜。
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import cache

# ---- 预渲染模型的公共工具。必须定义在下面 import 子模块之前：子模块在模块顶层用它 ----


def cached_render(project, out: Path, source: Path, params: dict, renderer, build, **kw):
    """来源数据、参数、渲染器源码任一变化才重算；返回 (产物路径, 是否命中缓存)。"""
    deps = {
        "source": cache.file_digest(source),
        "params": params,
        "renderer": cache.file_digest(Path(renderer.__file__)),
    }
    if out.exists() and cache.is_fresh(out, deps):
        return out, True
    out = build(project, **kw)
    cache.mark(out, deps)
    return out, False


def ensure_source(project) -> Path:
    src = project.data / "tg3d.npz"
    if not src.exists():
        from . import tg3d

        tg3d.build(project)
    return src


def finish_precomputed(project, model: str, source: str, params: dict, note: str,
                       src: Path, renderer, build_fn) -> dict:
    out, hit = cached_render(
        project, project.build / model / "tg3d.npz", src, params, renderer, build_fn,
        name="tg3d", **params,
    )
    meta = precomputed_meta(project, model, note, source, out, params, hit)
    (project.data / f"{model}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def precomputed_meta(project, model: str, note: str, source: str, out: Path,
                     params: dict, hit: bool) -> dict:
    """预渲染数据的 meta：它不是数值验证对象，但要声明自己依赖谁（路径相对项目目录）。"""
    return {
        "model": model,
        "model_kind": "precomputed-render",
        "validation_scope": "rendering",
        "note": note,
        "inputs": [source],
        "outputs": [out.relative_to(project.dir).as_posix()],
        "params": params,
        "checks": {k: params[k] for k in ("frames", "size") if k in params} | {"cached": hit},
    }


from . import cloud, tg2d, tg3d, volume  # noqa: E402
from . import ym_instanton, ym_kink, ym_su2comm
from . import ym_beta, ym_su2site, ym_wilson_area
from . import ym_lattice_finite, ym_os_reflection, ym_scaling
from . import ym_plaquette_expand  # noqa: E402
from . import ep01_bridges  # noqa: E402
from . import ep02_surfaces  # noqa: E402

REGISTRY = {
    "ep01_bridges": ep01_bridges.build,
    "ep02_surfaces": ep02_surfaces.build,
    "tg2d": tg2d.build,
    "tg3d": tg3d.build,
    "volume": volume.build,
    "cloud": cloud.build,
    "ym_instanton": ym_instanton.build,
    "ym_su2comm": ym_su2comm.build,
    "ym_kink": ym_kink.build,
    "ym_beta": ym_beta.build,
    "ym_su2site": ym_su2site.build,
    "ym_wilson_area": ym_wilson_area.build,
    "ym_lattice_finite": ym_lattice_finite.build,
    "ym_os_reflection": ym_os_reflection.build,
    "ym_scaling": ym_scaling.build,
    "ym_plaquette_expand": ym_plaquette_expand.build,
}
