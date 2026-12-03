"""Optional ASR-based podcast metrics.

Word error rate needs an ASR model. If ``mlx-whisper`` is installed
(``pip install mlx-whisper``, Apple-silicon native) the rendered episode is
transcribed and compared with the script; otherwise WER is reported as None.
"""
from __future__ import annotations

import re
from pathlib import Path


def _norm(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def wer(reference: str, hypothesis: str) -> float:
    r, h = _norm(reference), _norm(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return round(prev[-1] / len(r), 3)


def asr_wer(audio_path: Path, script: dict, model: str = "mlx-community/whisper-base-mlx") -> dict:
    reference = " ".join(t["text"] for s in script["segments"] for t in s["turns"])
    try:
        import mlx_whisper  # type: ignore
    except ImportError:
        return {"wer": None, "note": "install mlx-whisper to compute WER"}
    hyp = mlx_whisper.transcribe(str(audio_path), path_or_hf_repo=model)["text"]
    return {"wer": wer(reference, hyp), "asr_model": model, "hypothesis_words": len(_norm(hyp))}
