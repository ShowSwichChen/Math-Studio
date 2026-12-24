"""Opt-in, local narration and music. Never fall back to online TTS."""

import json
import os
import re
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path

from . import cache, lexicon
from .media import duration, ffmpeg, run

WORKER = Path(__file__).with_name("voice_worker.py")
NORM = Path.home() / ".dsh/skills/indextts-narration/scripts"


def chars(text):
    return "".join(c for c in text if c.isalnum())


def align(model, path, text, seconds):
    import numpy as np

    pcm = subprocess.check_output(
        [
            ffmpeg(),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ]
    )
    segments, _ = model.transcribe(
        np.frombuffer(pcm, dtype="<f4").copy(),
        language="zh",
        word_timestamps=True,
        condition_on_previous_text=False,
        beam_size=5,
    )
    from opencc import OpenCC
    simplified = OpenCC("t2s")
    heard = []
    for seg in segments:
        for word in seg.words or []:
            s = chars(simplified.convert(word.word))
            a, b = word.start, min(seconds, word.end)
            for k, c in enumerate(s):
                heard.append(
                    (c, a + (b - a) * k / len(s), a + (b - a) * (k + 1) / len(s))
                )
    actual = "".join(x[0] for x in heard)
    target = chars(text)
    sm = SequenceMatcher(None, target, actual, autojunk=False)
    if (
        not heard
        or not target
        or sm.ratio() < float(os.environ.get("MATHSTUDIO_ALIGN_MIN_RATIO", "0.82"))
        or abs(len(heard) - len(target)) > max(2, len(target) * 0.18)
    ):
        raise ValueError(f"回读偏差过大，人工复听 {path} | {actual} | {target}")
    result = []
    for tag, i, j, a, b in sm.get_opcodes():
        if i == j:
            continue
        if tag == "equal":
            result.extend(heard[a:b])
        else:
            left = heard[a - 1][2] if a else 0
            right = heard[b][1] if b < len(heard) else seconds
            for k in range(i, j):
                result.append(
                    (
                        target[k],
                        left + (right - left) * (k - i) / (j - i),
                        left + (right - left) * (k + 1 - i) / (j - i),
                    )
                )
    words = []
    for c, a, b in result:
        a = max(words[-1][2] if words else 0, min(seconds, round(a, 3)))
        words.append([c, a, max(a, min(seconds, round(b, 3)))])
    return words, actual, round(sm.ratio(), 4)


def prepare(project, sb, force, only):
    opts = dict(project.cfg["local_voice"])
    engine = opts["engine"]
    if engine not in ("VoiceDesign", "CustomVoice", "index25"):
        raise ValueError(engine)
    if only:
        raise ValueError("本地模式请用完整 tts，未变的 beat 会命中缓存")
    py = Path(os.getenv("MATHSTUDIO_QWEN_PYTHON", sys.executable))
    if engine == "index25":
        py = Path(os.getenv("MATHSTUDIO_INDEX_PYTHON", sys.executable))
        ref = (project.dir / opts["ref"]).resolve()
        if not ref.is_file():
            raise FileNotFoundError(ref)
        opts.update(ref=str(ref), ref_digest=cache.file_digest(ref))
    elif not opts.get("instruct"):
        raise ValueError("local_voice.instruct 必填")
    sys.path.insert(0, str(NORM))
    try:
        from norm import clean, spoken
    finally:
        sys.path.pop(0)
    base = project.audio / "local"
    base.mkdir(parents=True, exist_ok=True)
    done, pending, lines = {}, {}, []
    scheduled = set()
    for seq in sb.sequences:
        for beat in seq.beats:
            text = clean(spoken(lexicon.spoken(beat.text, project)))
            sentences = re.findall(r".*?[。！？；]+[”’」』]*|.+$", text, re.S)
            parts = []
            for sentence in sentences:
                if parts and len(parts[-1]) + len(sentence) <= 80:
                    parts[-1] += sentence
                else:
                    parts.append(sentence)
            voice_key = cache.digest(opts, parts, cache.file_digest(WORKER))
            key = cache.digest(voice_key, cache.file_digest(__file__))
            path = project.audio / (beat.id + ".mp3")
            meta = path.with_suffix(".words.json")
            deps = {"local_voice": key}
            if not force and cache.is_fresh(path, deps) and meta.exists():
                rec = json.loads(meta.read_text(encoding="utf8"))
                if rec.get("audio_digest") == cache.file_digest(path):
                    done[beat.id] = dict(rec, cached=True)
                    continue
            if not parts or any(len(p) > 90 for p in parts):
                raise ValueError(f"{beat.id} 请检查口播或拆短句")
            wavs = [base / f"{voice_key}-{n}.wav" for n in range(len(parts))]
            for part, wav in zip(parts, wavs):
                if (force or not wav.exists()) and str(wav) not in scheduled:
                    lines.append(dict(text=part, out=str(wav)))
                    scheduled.add(str(wav))
            pending[beat.id] = (text, wavs, path, meta, deps)
    if not pending:
        return done
    job = base / "job.json"
    for i in range(0, len(lines), 30):
        job.write_text(
            json.dumps(dict(opts, lines=lines[i : i + 30]), ensure_ascii=False),
            encoding="utf8",
        )
        subprocess.run(
            [str(py), str(WORKER), str(job)],
            check=True,
            env=dict(os.environ, PYTHONIOENCODING="utf-8"),
        )
    from faster_whisper import WhisperModel

    model = WhisperModel(
        os.environ["MATHSTUDIO_WHISPER_DIR"], device="cpu", compute_type="int8", local_files_only=True
    )
    for bid, (text, wavs, path, meta, deps) in pending.items():
        tmp = path.with_suffix(".part.mp3")
        inputs = [arg for p in wavs for arg in ("-i", str(p))]
        run(
            [
                ffmpeg(),
                "-y",
                *inputs,
                "-filter_complex",
                "".join(f"[{i}:a]" for i in range(len(wavs)))
                + f"concat=n={len(wavs)}:v=0:a=1",
                "-b:a",
                "192k",
                str(tmp),
            ]
        )
        dur = round(duration(tmp), 3)
        words, actual, score = align(model, tmp, text, dur)
        rec = dict(
            beat=bid,
            duration=dur,
            words=words,
            align="whisper-estimated",
            spoken=text,
            voice=engine,
            rate="native",
            asr=actual,
            similarity=score,
            audio_digest=cache.file_digest(tmp),
        )
        if actual != chars(text):
            print(f"复听 {bid} 回读相似度 {score:.1%} | {actual}")
        tmp.replace(path)
        meta.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf8")
        cache.mark(path, deps)
        done[bid] = rec
    return done


def mix(project, audio, planned):
    opts = project.cfg["local_music"]
    music = project.dir / opts["file"]
    out = audio.with_suffix(".mix.wav")
    gain = float(opts.get("gain_db", -22))
    if not -60 <= gain <= 0:
        raise ValueError("gain_db 应在 -60 到 0 之间")
    run(
        [
            ffmpeg(),
            "-y",
            "-i",
            str(audio),
            "-i",
            str(music),
            "-filter_complex",
            "[0:a]pan=stereo|c0=c0|c1=c0[v];"
            f"[1:a]atrim=duration={planned},volume={gain}dB,afade=t=out:st={max(0, min(planned, duration(music)) - 1)}:d=1[m];"
            "[v][m]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.94:latency=1",
            "-ar",
            "48000",
            str(out),
        ]
    )
    return out

