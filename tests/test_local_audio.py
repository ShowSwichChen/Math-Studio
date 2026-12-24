"""Local speech timing and failure cases, no GPU or network needed."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mathstudio import local_audio as audio
from mathstudio import cli


class Alignment(unittest.TestCase):
    def test_compose_cache_without_duration(self):
        args = SimpleNamespace(project="smoke", sequence=None)
        with patch.object(cli, "_project"), patch.object(
            cli.compose_mod, "make_film", return_value={"cached": True, "frames": 322}
        ):
            self.assertEqual(cli.cmd_compose(args), 0)

    def align(self, heard, wanted):
        tokens = [
            SimpleNamespace(word=word, start=i * 0.25, end=(i + 1) * 0.25)
            for i, word in enumerate(heard)
        ]
        model = SimpleNamespace(
            transcribe=lambda *a, **kw: ([SimpleNamespace(words=tokens)], None)
        )
        with patch.object(audio.subprocess, "check_output", return_value=bytes(800)):
            return audio.align(model, "sample.wav", wanted, 3)

    def test_original_text_and_monotone(self):
        words, heard, score = self.align(["轻轻", "的", "捏一捏。"], "轻轻地捏一捏。")
        self.assertEqual(heard, "轻轻的捏一捏")
        self.assertLess(score, 1)
        self.assertEqual("".join(x[0] for x in words), "轻轻地捏一捏")
        times = [t for w in words for t in w[1:]]
        self.assertEqual(times, sorted(times))
        self.assertLessEqual(times[-1], 3)

    def test_silence_or_wrong_sentence_rejected(self):
        for heard in ([], ["这完全是另一句"]):
            with self.assertRaises(ValueError):
                self.align(heard, "轻轻地捏一捏")

    def test_unknown_engine_rejected(self):
        project = SimpleNamespace(cfg={"local_voice": {"engine": "unknown"}})
        with self.assertRaises(ValueError):
            audio.prepare(project, None, False, [])
