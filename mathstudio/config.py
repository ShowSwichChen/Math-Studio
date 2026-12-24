"""项目配置：目录布局、默认值、studio.yaml 读取。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # math-studio/

DEFAULT = {
    "fps": 30,
    "resolution": [1920, 1080],
    "lead_in": 0.35,
    "tail_out": 0.45,
    "font": "Microsoft YaHei",
    "voice": "zh-CN-YunxiNeural",
    "rate": "+8%",
    "subtitle_chars": 14,
    "audience": "undergraduate",
    # 加速：默认切段并行烧字幕 + 硬件编码（无 NVENC 自动回落 x264）
    "burn_segments": 8,
    "max_parallel_burns": 8,
    "max_inflight_encoders": 8,
    "x264_preset": "veryfast",
    "x264_crf": 20,
    "palette": {
        "bg": "#0E1116",
        "fg": "#E8EAED",
        "dim": "#8B93A1",
        "a": "#65B7E8",
        "b": "#FFD16B",
        "c": "#7FD1A8",
        "bad": "#E8837A",
        "gone": "#4A5160",
    },
    # 语义颜色：同一个数学量在整片里必须同色（跨 beat、跨镜头）
    "semantic_colors": {
        "velocity": "a",
        "vorticity": "b",
        "spectrum": "c",
        "pressure": "dim",
        "curvature": "b",
        "metric": "fg",
    },
}

@dataclass
class Project:
    dir: Path
    cfg: dict = field(default_factory=dict)

    @classmethod
    def open(cls, path: str | Path) -> "Project":
        d = Path(path).resolve()
        if not d.is_dir():
            raise SystemExit(f"项目目录不存在：{d}")
        cfg = json.loads(json.dumps(DEFAULT))  # deep copy
        f = d / "studio.yaml"
        if f.exists():
            import yaml

            loaded = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            for k, v in loaded.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
        return cls(dir=d, cfg=cfg)

    # ---- 路径 ----
    @property
    def build(self) -> Path:
        return self.dir / "build"

    @property
    def audio(self) -> Path:
        return self.build / "audio"

    @property
    def clips(self) -> Path:
        return self.build / "clips"

    @property
    def data(self) -> Path:
        return self.build / "data"

    @property
    def qa(self) -> Path:
        return self.build / "qa"

    @property
    def scenes(self) -> Path:
        return self.dir / "scenes"

    @property
    def storyboard(self) -> Path:
        return self.dir / "storyboard.md"

    @property
    def claims_file(self) -> Path:
        return self.dir / "claims.yaml"

    @property
    def concepts_file(self) -> Path:
        return self.dir / "concepts.yaml"

    @property
    def timing_file(self) -> Path:
        return self.build / "timing.json"

    def timing(self) -> dict:
        if not self.timing_file.exists():
            raise SystemExit(f"还没生成时间轴：{self.timing_file}（先跑 python -m mathstudio tts）")
        return json.loads(self.timing_file.read_text(encoding="utf-8"))

    def ensure(self) -> None:
        for p in (self.build, self.audio, self.clips, self.data, self.qa):
            p.mkdir(parents=True, exist_ok=True)

    # ---- 配置小工具 ----
    @property
    def fps(self) -> int:
        return int(self.cfg["fps"])

    @property
    def width(self) -> int:
        return int(self.cfg["resolution"][0])

    @property
    def height(self) -> int:
        return int(self.cfg["resolution"][1])

    @property
    def palette(self) -> dict:
        return self.cfg["palette"]

    def color(self, semantic: str) -> str:
        """语义名（velocity/vorticity/...）→ 颜色值。未登记的语义直接用原名当颜色。"""
        key = self.cfg.get("semantic_colors", {}).get(semantic, semantic)
        return self.cfg["palette"].get(key, key)

    def __getattr__(self, name: str):
        # 配置键直接可读：project.voice / project.subtitle_chars / project.lead_in
        cfg = object.__getattribute__(self, "cfg")
        if name in cfg:
            return cfg[name]
        raise AttributeError(name)

    @property
    def dist(self) -> Path:
        return self.dir / "dist"

    @property
    def board(self):
        """解析好的 Storyboard（惰性缓存）。注意 .storyboard 是文件路径。"""
        cached = self.__dict__.get("_board")
        if cached is None:
            from .storyboard import parse

            cached = parse(self.storyboard)
            self.__dict__["_board"] = cached
        return cached
