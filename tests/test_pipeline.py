"""流水线逻辑：按 scope 选数值检查、事件账本的合并与像素证据、渲染缓存依赖、多 Sequence 的 data。

这些测试用假项目目录和假解码器，不需要 manim / ffmpeg / 成片。
"""
from __future__ import annotations

import argparse
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mathstudio import cli, dataio, qa, render, snap
from mathstudio.config import DEFAULT, Project

STORYBOARD = """
# 测试片

## sq_a | A
scene: scenes/a.py
model: tg

- b001 | 第一段
  claims: C1
  narration: 先说一句。

## sq_b | B
scene: scenes/b.py
model: tg

- b002 | 第二段
  claims: C1
  narration: 再说一句。

## sq_c | C
scene: scenes/c.py
model: tg3d

- b003 | 第三段
  claims: C1
  narration: 第三句。
"""


def _project(root: Path, board: str = STORYBOARD) -> Project:
    (root / "storyboard.md").write_text(board, encoding="utf-8")
    (root / "build" / "data").mkdir(parents=True, exist_ok=True)
    (root / "build" / "qa").mkdir(parents=True, exist_ok=True)
    # 每个 Sequence 一个 10 s 的 beat；单段 qa 要靠它算该段在全片里的起始帧
    (root / "build" / "timing.json").write_text(json.dumps({"fps": 30, "beats": {
        "b001": {"duration": "10", "sequence": "sq_a"},
        "b002": {"duration": "10", "sequence": "sq_b"},
        "b003": {"duration": "10", "sequence": "sq_c"},
    }}), encoding="utf-8")
    return Project(dir=root, cfg=copy.deepcopy(DEFAULT))


def _dataset(project: Project, name: str, scope: str, t=None, **checks) -> None:
    arrays = {"omega": np.zeros((2, 2))}
    if t is not None:
        arrays["t"] = np.asarray(t)
    dataio.save(project.data / f"{name}.npz", arrays, {
        "model_kind": "test", "validation_scope": scope, "checks": checks,
    })


def _event(label: str, expected: int, actual: int | None) -> dict:
    return {"event_id": label, "beat": "b001", "expected_frame": expected,
            "actual_frame": actual, "fps": "30", "target_time": "0", "quantized_time": "0"}


def _by_id(checks: list[dict], cid: str) -> dict:
    hits = [c for c in checks if c["id"] == cid]
    return hits[-1]


def _blank_reader(same: bool):
    """假解码器：same=True 时所有帧都一样（画面没动）。"""
    def reader(video, wanted, fps):
        rng = np.random.default_rng(0)
        base = np.zeros((8, 8), dtype="float32")
        out = {}
        for i, f in enumerate(sorted(wanted)):
            if same:
                out[f] = base
            elif i % 2 == 0:
                out[f] = base
            else:
                out[f] = rng.uniform(0, 255, size=(8, 8)).astype("float32")
        return out
    return reader


class ScopeSelection(unittest.TestCase):
    def test_each_dataset_only_gets_the_checks_its_scope_allows(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            _dataset(p, "tg", qa.SCOPE_TIME, t=[0, 1 / 30, 2 / 30], l2_rel_omega=1e-12,
                     div_rel=1e-14, energy_budget_rel=1e-6, cfl_max=0.1)
            _dataset(p, "tg3d", qa.SCOPE_INITIAL, div_rel=1e-13)
            checks: list[dict] = []
            qa._numbers(p, checks)
            n1 = _by_id(checks, "Q-N1")["detail"]
            self.assertIn("tg.npz", n1)
            self.assertNotIn("tg3d", n1)          # 解析初值没有 L2，不拿它去套
            self.assertIn("tg3d.npz", _by_id(checks, "Q-N2a")["detail"])
            self.assertNotIn("tg3d", _by_id(checks, "Q-N2b")["detail"])
            self.assertEqual(_by_id(checks, "Q-N5")["status"], "PASS")

    def test_missing_scope_fails_instead_of_being_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            _dataset(p, "tg", "", div_rel=1e-14)
            checks: list[dict] = []
            qa._numbers(p, checks)
            self.assertEqual(_by_id(checks, "Q-N5")["status"], "FAIL")

    def test_one_bad_dataset_fails_its_check(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            _dataset(p, "tg", qa.SCOPE_TIME, l2_rel_omega=1e-12, div_rel=1e-14)
            _dataset(p, "tg2", qa.SCOPE_TIME, l2_rel_omega=0.5, div_rel=1e-14)
            checks: list[dict] = []
            qa._numbers(p, checks)
            self.assertEqual(_by_id(checks, "Q-N1")["status"], "FAIL")

    def test_snapshot_off_the_frame_grid_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            _dataset(p, "tg", qa.SCOPE_TIME, t=[0, 1 / 30, 0.5 / 30])
            checks: list[dict] = []
            qa._numbers(p, checks)
            self.assertEqual(_by_id(checks, "Q-N3")["status"], "FAIL")

    def test_no_data_is_fine_when_nothing_claims_numbers(self):
        """纯描述性影片（拓扑/示意）没有数值对象，Q-N0 不该判 FAIL。"""
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            checks: list[dict] = []
            qa._numbers(p, checks)
            c = _by_id(checks, "Q-N0")
            self.assertEqual(c["status"], "PASS")
            self.assertIn("不适用", c["detail"])

    def test_no_data_fails_when_a_claim_claims_numerical_evidence(self):
        """反过来：断言声称跑了数值却没数据，必须 FAIL——不能靠「没数据」蒙混过去。"""
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            p.claims_file.write_text(
                "claims:\n"
                "  - id: N1\n"
                "    kind: theorem\n"
                "    epistemic_status: established\n"
                "    review_status: verified\n"
                "    source_refs: [X]\n"
                "    evidence:\n"
                "      numerical: {state: passed, refs: [build/data/x.npz]}\n",
                encoding="utf-8")
            checks: list[dict] = []
            qa._numbers(p, checks)
            c = _by_id(checks, "Q-N0")
            self.assertEqual(c["status"], "FAIL")
            self.assertEqual(c["numerical_claims"], ["N1"])


class Ledger(unittest.TestCase):
    def test_pixel_evidence_and_stale_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            good = {"events": [_event("a_in", 100, 100)]}
            (p.qa / "events_sq_a.json").write_text(json.dumps(good), encoding="utf-8")
            (p.qa / "events_sq_b.json").write_text(json.dumps(good), encoding="utf-8")
            # storyboard 里已经没有 sq_old 了，它的旧账本不许进证据链
            (p.qa / "events_sq_old.json").write_text(
                json.dumps({"events": [_event("old", 5, 999)]}), encoding="utf-8")
            checks: list[dict] = []
            qa._ledger(p, "film", checks, reader=_blank_reader(same=False))
            c = _by_id(checks, "Q-A5")
            self.assertEqual(c["status"], "WARN")     # sq_c 没有账本：如实报未验证
            self.assertIn("sq_c", c["detail"])
            self.assertEqual(c["events"], 2)          # 旧账本的 999 帧偏差没有被算进去
            merged = json.loads((p.qa / "events_film.json").read_text(encoding="utf-8"))
            self.assertGreater(merged["events"][0]["pixel_change"], 0)

    def test_static_picture_at_anchor_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            (p.qa / "events_sq_a.json").write_text(
                json.dumps({"events": [_event("a_in", 100, 100)]}), encoding="utf-8")
            checks: list[dict] = []
            qa._ledger(p, "sq_a", checks, reader=_blank_reader(same=True))
            c = _by_id(checks, "Q-A5")
            self.assertEqual(c["status"], "FAIL")
            self.assertEqual(c["still"], ["a_in"])

    def test_drift_over_tolerance_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            (p.qa / "events_sq_a.json").write_text(
                json.dumps({"events": [_event("a_in", 100, 103)]}), encoding="utf-8")
            checks: list[dict] = []
            qa._ledger(p, "sq_a", checks, reader=_blank_reader(same=False))
            self.assertEqual(_by_id(checks, "Q-A5")["status"], "FAIL")

    def test_single_sequence_never_overwrites_film_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            (p.qa / "events_sq_a.json").write_text(
                json.dumps({"events": [_event("a_in", 100, 100)]}), encoding="utf-8")
            marker = {"events": [_event("keep_me", 1, 1)], "files": ["everything"]}
            (p.qa / "events_film.json").write_text(json.dumps(marker), encoding="utf-8")
            checks: list[dict] = []
            qa._ledger(p, "sq_a", checks, reader=_blank_reader(same=False))
            self.assertEqual(
                json.loads((p.qa / "events_film.json").read_text(encoding="utf-8")), marker)

    def test_no_ledger_is_a_warn_not_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            checks: list[dict] = []
            qa._ledger(p, "film", checks, reader=_blank_reader(same=False))
            c = _by_id(checks, "Q-A5")
            self.assertEqual(c["status"], "WARN")
            self.assertNotIn("sq_old", c["detail"])    # 旧文件不存在时不要凭空提它

    def test_duplicate_label_is_rejected(self):
        from fractions import Fraction

        from mathstudio import timeline as T
        led = T.EventLedger(fps=Fraction(30))
        led.log("b001", "x", "1/1")
        with self.assertRaises(ValueError):
            led.log("b001", "x", "2/1")


class RenderCache(unittest.TestCase):
    def test_data_deps_follow_declared_inputs_and_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            vol = p.build / "volume" / "tg3d.npz"
            vol.parent.mkdir(parents=True)
            vol.write_bytes(b"v1")
            (p.data / "tg3d.npz").write_bytes(b"source-v1")
            (p.data / "volume.meta.json").write_text(json.dumps({
                "inputs": ["build/data/tg3d.npz"], "outputs": ["build/volume/tg3d.npz"],
                "params": {"frames": 96},
            }), encoding="utf-8")
            before = render.data_deps(p, "volume")
            self.assertNotIn("missing", before.values())
            self.assertIn("params", before)
            vol.write_bytes(b"v2")
            self.assertNotEqual(render.data_deps(p, "volume"), before)
            (p.data / "volume.meta.json").write_text(json.dumps({
                "outputs": ["build/volume/tg3d.npz"], "params": {"frames": 48},
            }), encoding="utf-8")
            self.assertNotEqual(render.data_deps(p, "volume")["params"], before["params"])

    def test_npz_bytes_change_invalidates(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            _dataset(p, "tg", qa.SCOPE_TIME)
            before = render.data_deps(p, "tg")
            (p.data / "tg.npz").write_bytes((p.data / "tg.npz").read_bytes() + b"x")
            self.assertNotEqual(render.data_deps(p, "tg"), before)

    def test_meta_wall_time_does_not_invalidate(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            _dataset(p, "tg", qa.SCOPE_TIME)
            before = render.data_deps(p, "tg")
            path = p.data / "tg.meta.json"
            path.write_text(path.read_text(encoding="utf-8").replace(
                '"checks"', '"wall_seconds": 99.9, "checks"'), encoding="utf-8")
            self.assertEqual(render.data_deps(p, "tg"), before)

    def test_only_modules_the_scene_imports_are_tracked(self):
        with tempfile.TemporaryDirectory() as d:
            scene = Path(d) / "scene.py"
            scene.write_text("from manim import *\nfrom mathstudio.scene import SequenceScene\n",
                              encoding="utf-8")
            digest, modules = render.package_digest(scene)
            self.assertIn("mathstudio.scene", modules)
            self.assertIn("mathstudio.timeline", modules)      # scene.py 的传递依赖
            self.assertNotIn("mathstudio.cli", modules)         # 改 CLI 提示文案不该让分片失效
            self.assertNotIn("mathstudio.qa", modules)
            self.assertEqual(render.package_digest(scene), (digest, modules))
            self.assertEqual(len(digest), 16)

    def test_visuals_is_tracked_only_when_imported(self):
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "a.py"
            a.write_text("from mathstudio import visuals\n", encoding="utf-8")
            b = Path(d) / "b.py"
            b.write_text("from mathstudio.scene import SequenceScene\n", encoding="utf-8")
            self.assertIn("mathstudio.visuals", render.package_digest(a)[1])
            self.assertNotIn("mathstudio.visuals", render.package_digest(b)[1])


class MultiModelSequence(unittest.TestCase):
    def test_model_line_accepts_several_models(self):
        with tempfile.TemporaryDirectory() as d:
            board = STORYBOARD.replace("model: tg3d", "model: tg3d， cloud")   # 全角逗号也认
            p = _project(Path(d), board)
            self.assertEqual(p.board.models("sq_a"), ["tg"])
            self.assertEqual(p.board.models("sq_c"), ["tg3d", "cloud"])

    def test_every_listed_model_runs(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d), STORYBOARD.replace("model: tg3d", "model: tg3d, cloud"))
            seen: list[str] = []
            with patch.dict(cli.models.REGISTRY, {
                "tg": lambda project: seen.append("tg"),
                "tg3d": lambda project: seen.append("tg3d"),
                "cloud": lambda project: seen.append("cloud"),
            }, clear=True):
                cli.cmd_data(argparse.Namespace(project=str(p.dir), sequence="sq_c"))
            self.assertEqual(seen, ["tg3d", "cloud"])


class MultiSequenceData(unittest.TestCase):
    def test_every_model_runs_once_even_when_shared(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            seen: list[str] = []
            def fake(project):
                seen.append(project.dir.name)
                return {"model": "x", "checks": {}}

            with patch.dict(cli.models.REGISTRY, {"tg": fake, "tg3d": fake}, clear=True):
                rc = cli.cmd_data(argparse.Namespace(project=str(p.dir), sequence=None))
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen), 2)       # tg 被 sq_a / sq_b 共用，只跑一次

    def test_single_sequence_option_runs_only_that_one(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            seen: list[str] = []
            with patch.dict(cli.models.REGISTRY, {
                "tg": lambda project: seen.append("tg"),
                "tg3d": lambda project: seen.append("tg3d"),
            }, clear=True):
                cli.cmd_data(argparse.Namespace(project=str(p.dir), sequence="sq_c"))
            self.assertEqual(seen, ["tg3d"])


class SnapTargets(unittest.TestCase):
    """snap：--times / --events 解析为 Sequence 本地秒与稳定文件名；默认末帧。"""

    def test_times_are_local_seconds_with_frame_names(self):
        with tempfile.TemporaryDirectory() as d:
            rows = snap.resolve_targets(_project(Path(d)), "sq_a", times="0, 1.5 ,10")
        self.assertEqual([r["seconds"] for r in rows], [0.0, 1.5, 10.0])
        self.assertEqual([r["name"] for r in rows],
                         ["t000.000_f00000", "t001.500_f00045", "t010.000_f00300"])

    def test_time_outside_sequence_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            for bad in ("10.1", "-1", "abc"):
                with self.assertRaises(ValueError, msg=bad):
                    snap.resolve_targets(p, "sq_a", times=bad)

    def test_event_global_frame_becomes_local_time(self):
        # sq_b 从全片第 300 帧开始；账本里的 expected_frame 是全片帧号
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            (p.qa / "events_sq_b.json").write_text(
                json.dumps({"events": [_event("hook_in", 355, 357)]}), encoding="utf-8")
            rows = snap.resolve_targets(p, "sq_b", events="hook_in")
        self.assertEqual(rows[0]["name"], "event_hook_in_f00355")
        self.assertAlmostEqual(rows[0]["seconds"], 55 / 30)

    def test_event_errors_are_actionable(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            with self.assertRaisesRegex(ValueError, "没有事件账本"):
                snap.resolve_targets(p, "sq_a", events="x")
            (p.qa / "events_sq_a.json").write_text(
                json.dumps({"events": [_event("known", 10, 10)]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "可选.*known"):
                snap.resolve_targets(p, "sq_a", events="nope")
            # 账本里有别的 Sequence 的帧号也不能拿来当本段时刻
            (p.qa / "events_sq_a.json").write_text(
                json.dumps({"events": [_event("other", 950, 950)]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "不在 sq_a 内"):
                snap.resolve_targets(p, "sq_a", events="other")

    def test_default_and_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            self.assertEqual(snap.resolve_targets(p, "sq_a"),
                             [{"name": "last", "seconds": None}])
            rows = snap.resolve_targets(p, "sq_a", times="1,1.0, 2")
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["seconds"] for r in rows], [1.0, 2.0])


class SnapRun(unittest.TestCase):
    """snap 调用 Manim 的方式：png 静帧、不写视频、按目标决定是否给定点时刻。"""

    def _run(self, target):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = _project(Path(tmp.name))
        (p.dir / "scenes").mkdir()
        (p.dir / "scenes" / "a.py").write_text(
            'from manim import *\n\n\nclass A(Scene):\n    pass\n',
            encoding="utf-8")
        calls = []

        def fake(cmd, **kwargs):
            calls.append((cmd, kwargs["env"]))
            media = Path(cmd[cmd.index("--media_dir") + 1])
            name = cmd[cmd.index("-o") + 1]
            out = media / "images" / "a" / f"{name}.png"
            out.parent.mkdir(parents=True)
            out.write_bytes(b"png")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with patch.object(snap.subprocess, "run", fake):
            path = snap._run_one(p, "sq_a", "sketch", target)
        return p, path, calls[0]

    def test_last_frame_uses_native_png_without_time(self):
        p, path, (cmd, env) = self._run({"name": "last", "seconds": None})
        self.assertEqual(path.read_bytes(), b"png")
        self.assertEqual(path, p.build / "snaps" / "sq_a" / "last.png")
        self.assertEqual(cmd[cmd.index("--format") + 1], "png")
        self.assertEqual(cmd[-2:], [str(p.dir / "scenes" / "a.py"), "A"])
        self.assertEqual(env["MATHSTUDIO_SNAP"], "1")
        self.assertEqual(env["MATHSTUDIO_SEQUENCE"], "sq_a")
        self.assertNotIn("MATHSTUDIO_SNAP_TIME", env)

    def test_mid_time_sets_env_and_deduplicates_name(self):
        p, path, (cmd, env) = self._run({"name": "t001.500_f00045", "seconds": 1.5})
        self.assertEqual(env["MATHSTUDIO_SNAP_TIME"], "1.5")
        self.assertEqual(cmd[cmd.index("-o") + 1], "t001.500_f00045")
        self.assertEqual(path.name, "t001.500_f00045.png")

    def test_end_time_falls_back_to_native_last_frame(self):
        # 目标就是末尾：交给 Manim 原生末帧路径，不做定点插值
        _, _, (_, env) = self._run({"name": "t010.000_f00300", "seconds": 10.0})
        self.assertNotIn("MATHSTUDIO_SNAP_TIME", env)


class SnapCli(unittest.TestCase):
    def test_multi_sequence_requires_sequence(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d))
            with self.assertRaises(SystemExit):
                cli.cmd_snap(argparse.Namespace(project=str(p.dir), sequence=None, times=None,
                                                events=None, preset="sketch"))

    def test_single_sequence_defaults_and_routes(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d), board=STORYBOARD.split("## sq_b")[0])
            with patch.object(cli.snap_mod, "make", return_value=[
                {"sequence": "sq_a", "preset": "sketch", "seconds": None, "output": "x.png"},
            ]) as make:
                rc = cli.cmd_snap(argparse.Namespace(project=str(p.dir), sequence=None, times="0,1",
                                                     events=None, preset="sketch"))
            self.assertEqual(rc, 0)
            make.assert_called_once_with(p, "sq_a", times="0,1", events=None, preset="sketch")

    def test_main_dispatches_snap(self):
        with patch.object(cli, "_project"), \
                patch.object(cli.snap_mod, "make", return_value=[]) as make:
            rc = cli.main(["snap", "projects/x", "--sequence", "sq_a", "--events", "e1",
                           "--preset", "preview"])
        self.assertEqual(rc, 0)
        self.assertEqual(make.call_args.kwargs["events"], "e1")
        self.assertEqual(make.call_args.kwargs["preset"], "preview")


class BuildWithoutData(unittest.TestCase):
    """没有 model: 的影片（纯描述性）不该被 data 步骤挡死。"""

    BOARD = """
# 无数据片

## sq_t | T

- b001 | 只讲话
  narration: 这是一句旁白。
"""

    def test_data_step_is_skipped_when_nothing_declares_a_model(self):
        with tempfile.TemporaryDirectory() as d:
            p = _project(Path(d), self.BOARD)
            with patch.object(cli, "cmd_data") as data_step, \
                    patch.object(cli, "cmd_tts", return_value=0), \
                    patch.object(cli, "cmd_render", return_value=0), \
                    patch.object(cli, "cmd_compose", return_value=0), \
                    patch.object(cli, "cmd_qa", return_value=0), \
                    patch.object(cli, "cmd_dist", return_value=0):
                rc = cli.cmd_build(argparse.Namespace(project=str(p.dir), sequence=None,
                                                      preset="sketch", jobs=1))
        self.assertEqual(rc, 0)
        data_step.assert_not_called()


if __name__ == "__main__":
    unittest.main()
