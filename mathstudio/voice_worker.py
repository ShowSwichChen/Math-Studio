"""Run in the Qwen or IndexTTS venv. Input is a local UTF-8 job file."""

import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import soundfile as sf
import torch

job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
engine = job["engine"]
if engine == "index25":
    sys.path.insert(0, os.environ["MATHSTUDIO_INDEX_SRC"])
    from indextts.infer_v2_5 import IndexTTS2

    model = IndexTTS2(
        cfg_path=str(Path(os.environ["MATHSTUDIO_INDEX_DIR"]) / "config.yaml"),
        model_dir=os.environ["MATHSTUDIO_INDEX_DIR"],
        use_bf16=True,
        use_cuda_kernel=False,
    )
else:
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        os.environ["MATHSTUDIO_QWEN_DIR"],
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
for row in job["lines"]:
    t = time.monotonic()
    torch.manual_seed(job.get("seed", 42))
    final = Path(row["out"]).absolute()
    wav = str(final.with_suffix(".part.wav"))
    if engine == "index25":
        model.infer(
            spk_audio_prompt=job["ref"],
            text=row["text"],
            output_path=wav,
            lang="zh",
            duration_factor=job.get("factor", 0.95),
            verbose=False,
        )
    else:
        args = dict(text=row["text"], language="Chinese", instruct=job["instruct"])
        if engine == "VoiceDesign":
            audio, sr = model.generate_voice_design(**args)
        else:
            audio, sr = model.generate_custom_voice(
                **args, speaker=job.get("speaker", "serena")
            )
        sf.write(wav, audio[0], sr)
    duration = sf.info(wav).duration
    if duration < 0.1:
        raise ValueError("Empty audio: " + wav)
    Path(wav).replace(final)
    print(final, duration, "seconds, generation", time.monotonic() - t, flush=True)

