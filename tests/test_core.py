"""核心逻辑：分镜、断言、概念、有理数时间轴、缓存、事件账本。

这些测试是 E2 证据：它们证明「结构被强制执行」，不证明数学正确。
"""
from __future__ import annotations

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from mathstudio import cache, claims as C, concepts as K, storyboard as S, timeline as T

SB = """
# 测试片

## sq1 | 第一条

- b010 | 速度场
  claims: tg-decay
  concepts: vorticity, norm
  intent: show_vortices
  takeaway: 速度场有空间结构
  narration: 周期区域里，速度场围成一圈圈涡旋。
  visual: V3

- b020 | 涡量
  claim_refs: tg-decay
  concept_refs: vorticity
  narration: 涡量描述局部旋转，而不是速度大小。
"""

CLAIMS = """
- id: tg-decay
  kind: theorem
  epistemic_status: established
  review_status: verified
  statement: 二维 TG 解的涡量峰值按 exp(-2νt) 衰减。
  assumptions: [周期区域, 无外力]
  source_refs: [derive_tg.py]
  derivation: derive_tg.py
  evidence:
    literature: {state: pending}
    symbolic: {state: passed, refs: [derive_tg.py]}
    numerical: {state: passed, refs: [data.npz]}

- id: cascade
  kind: analogy
  epistemic_status: not_applicable
  review_status: pending
  statement: 二维级联像往小漩涡倒能量。
"""

CONCEPTS = """
- id: velocity
  name: 速度场
  requires: []
- id: vorticity
  name: 涡量
  requires: [velocity]
- id: norm
  name: 归一化
  requires: []
"""


def writes(tmp: Path, name: str, text: str) -> Path:
    p = tmp / name
    p.write_text(text, encoding="utf-8")
    return p


class StoryboardTest(unittest.TestCase):
    def test_shape_and_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            sb = S.parse(writes(Path(d), "s.md", SB))
        self.assertEqual(len(sb.beats), 2)
        self.assertEqual(sb.title, "测试片")
        b1, b2 = sb.beats
        self.assertEqual(b1.claims, ["tg-decay"])
        self.assertEqual(b1.takeaway, "速度场有空间结构")
        self.assertEqual(b2.claims, ["tg-decay"])  # claim_refs 别名
        self.assertEqual(b2.concepts, ["vorticity"])
        self.assertEqual(sb.sequence_of("b020").id, "sq1")


class ClaimsTest(unittest.TestCase):
    def reg(self) -> tuple[C.Registry, list]:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            r = C.load(writes(tmp, "claims.yaml", CLAIMS))
            sb = S.parse(writes(tmp, "s.md", SB))
            beats = sb.beats
        for b in beats:
            for cid in b.claims:
                r.add_used(cid, b.id)
        return r, beats

    def test_clean_registry(self) -> None:
        r, _ = self.reg()
        errs = [i for i in r.validate(strict=True) if i.level == "error"]
        self.assertEqual(errs, [], errs)

    def test_verified_needs_passed_evidence(self) -> None:
        r, _ = self.reg()
        c = r.get("tg-decay")
        c.evidence["symbolic"] = {"state": "pending"}
        c.evidence["numerical"] = {"state": "failed", "refs": ["x"]}
        msgs = [i.msg for i in r.validate() if i.level == "error"]
        self.assertTrue(any("verified" in m for m in msgs), msgs)

    def test_kind_epi_mismatch(self) -> None:
        r, _ = self.reg()
        r.get("cascade").epistemic_status = "established"
        msgs = [i.msg for i in r.validate() if i.level == "error"]
        self.assertTrue(any("不能是 established" in m for m in msgs), msgs)

    def test_hard_claim_pending_blocks_strict(self) -> None:
        r, _ = self.reg()
        r.get("tg-decay").review_status = "pending"
        strict = [i for i in r.validate(strict=True) if i.level == "error"]
        self.assertTrue(any("未审的核心断言" in i.msg for i in strict), strict)

    def test_soft_claim_needs_hedge_in_narration(self) -> None:
        r, beats = self.reg()
        b = beats[1]
        b.claims = ["cascade"]
        b.narration = "二维级联就是往小漩涡倒能量。"  # 没有限定词
        errs = [i for i in r.check_beats(beats) if i.level == "error"]
        self.assertTrue(any("cascade" in i.msg for i in errs), errs)
        b.narration = "类比地说，二维级联像往小漩涡倒能量。"
        errs = [i for i in r.check_beats(beats) if i.level == "error"]
        self.assertFalse(any("cascade" in i.msg for i in errs), errs)

    def test_dangling_reference(self) -> None:
        r, beats = self.reg()
        beats[0].claims = ["nope"]
        errs = [i for i in r.check_beats(beats) if i.level == "error"]
        self.assertTrue(any("未登记" in i.msg for i in errs), errs)


class ConceptsTest(unittest.TestCase):
    def graph(self) -> dict:
        with tempfile.TemporaryDirectory() as d:
            return K.load(writes(Path(d), "c.yaml", CONCEPTS))

    def test_order_and_cycles(self) -> None:
        g = self.graph()
        self.assertLess(K.topo_order(g).index("velocity"), K.topo_order(g).index("vorticity"))
        g["velocity"].requires = ["vorticity"]  # 制造环
        self.assertTrue(K.cycles(g))

    def test_undefined_requires(self) -> None:
        g = self.graph()
        g["vorticity"].requires = ["ghost"]
        with tempfile.TemporaryDirectory() as d:
            sb = S.parse(writes(Path(d), "s.md", SB))
            errs = [i for i in K.check(g, sb.beats) if i.level == "error"]
        self.assertTrue(any("ghost" in i.msg for i in errs), errs)


class TimelineTest(unittest.TestCase):
    def test_frame_at_basics(self) -> None:
        fps = Fraction(30)
        self.assertEqual(T.frame_at(T.as_time(0), fps), 0)
        self.assertEqual(T.frame_at(T.as_time(24), fps), 720)
        self.assertEqual(T.frame_at(T.as_time(0.5), fps), 15)
        # 半帧 tie：0.5 帧向上进位到第 1 帧
        self.assertEqual(T.frame_at(Fraction(1, 60), fps), 1)
        self.assertEqual(T.frame_at(T.as_time("12/1"), fps), 360)
        self.assertEqual(T.segment_frames(T.as_time(6), T.as_time(12), fps), 180)

    def test_no_float_roundtrip(self) -> None:
        t = T.as_time(0.1)
        self.assertEqual(t, Fraction(1, 10))  # 不是 3602879701896397/36028797018963968

    def test_ntsc_projection(self) -> None:
        ntsc = Fraction(30000, 1001)
        f = T.frame_at(T.as_time("1/1"), ntsc)
        self.assertEqual(f, 30)  # 1s * 29.97 = 29.97 -> 30
        self.assertLess(abs(Fraction(f) / ntsc - 1), Fraction(1, 30))

    def test_long_sequence_drift(self) -> None:
        fps = Fraction(30)
        # 3600 个 0.017s 的碎片拼起来应等于 61.2s 的全局帧号，不允许逐段累积误差
        spans = []
        for i in range(3600):
            spans.append(T.BeatSpan(f"b{i}", Fraction(i * 17, 1000), Fraction(0), Fraction(17, 1000),
                                    Fraction((i + 1) * 17, 1000), fps))
        self.assertEqual(spans[-1].end_frame, T.frame_at(Fraction(612, 10), fps))
        self.assertEqual(sum(s.frames for s in spans), spans[-1].end_frame)

    def test_plan_fixed_beats(self) -> None:
        timing = {"beats": [
            {"id": "b1", "duration": "5/1", "lead_in": "1/2", "tail_out": "1/2"},
            {"id": "b2", "duration": "5/1", "lead_in": "1/2", "tail_out": "1/2"},
        ]}
        spans = T.plan(timing, Fraction(30))
        self.assertEqual(spans[0].start_frame, 0)
        self.assertEqual(spans[0].end_frame, 180)
        self.assertEqual(spans[0].frames, 180)
        self.assertEqual(spans[1].start_frame, 180)
        self.assertEqual(T.total_frames(spans), 360)

    def test_collision(self) -> None:
        ev = [{"event_id": "a", "target_time": "1/1"}, {"event_id": "b", "target_time": "1/1"}]
        self.assertEqual(len(T.check_collisions(ev, Fraction(30))), 1)
        self.assertEqual(T.check_collisions([{"event_id": "a", "target_time": "1/1"}], Fraction(30)), [])


class CacheTest(unittest.TestCase):
    def test_invalidates_on_input(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.mp4"
            p.write_text("x", encoding="utf-8")
            cache.mark(p, {"scene": "a"})
            self.assertTrue(cache.is_fresh(p, {"scene": "a"}))
            self.assertFalse(cache.is_fresh(p, {"scene": "b"}))


class LedgerTest(unittest.TestCase):
    def test_drift(self) -> None:
        led = T.EventLedger(fps=Fraction(30))
        led.log("b1", "e1", "1/1")
        led.log("b1", "e2", "2/1")
        led.attach_actual("e1", 30, "render_clock")
        led.attach_actual("e2", 65, "render_clock")
        self.assertEqual(len(led.drift(tolerance_frames=2)), 1)
        self.assertEqual(led.drift()[0]["event_id"], "e2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
