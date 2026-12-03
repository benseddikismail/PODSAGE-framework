"""Text to speech.

Backends (PODSAGE_TTS):
  kokoro  Kokoro-82M (Apache-2.0). Runs on the Mac GPU, returns word timestamps.
  say     macOS built-in voices, used only when Kokoro is not installed.
  none    transcript only.

The word timestamps matter as much as the voice quality: the producer uses them
to place listener reactions at sentence ends and to highlight the transcript.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

log = logging.getLogger("podsage.tts")
SR = 24000
KOKORO_BASE_SPEED = 0.85  # Kokoro at speed 1.0 reads our scripts at ~170 wpm; this makes rate 1.0 about 150 wpm
SAY_VOICES = {"host": "Daniel", "guest": "Samantha"}

# Kokoro is weak on very short utterances, so each listener reaction is spoken as the
# start of a longer carrier sentence and cut out using the word timestamps.
REACTIONS = {
    "Right.": "Right. That makes sense to me now.",
    "Yeah.": "Yeah. That makes sense to me now.",
    "Okay.": "Okay. That makes sense to me now.",
    "Oh, wow.": "Oh, wow. I did not know that at all.",
    "Really?": "Really? I did not know that at all.",
    "I see.": "I see. That makes sense to me now.",
}

_SPOKEN = [(r"\bCO2\b", "C O two"), (r"\bH2O\b", "H two O"), (r"\bO2\b", "O two"), (r"\s*→\s*", " becomes "),
           (r"\s*=\s*", " equals "), (r"\s+\+\s+", " plus "), (r"%", " percent"), (r"[*_#`]", "")]


def spoken(text: str) -> str:
    """Rewrite symbols a narrator would say as words."""
    for pat, rep in _SPOKEN:
        text = re.sub(pat, rep, text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class Clip:
    audio: np.ndarray
    words: list[dict] = field(default_factory=list)  # {"w", "s", "e"} in seconds from the clip start

    @property
    def seconds(self) -> float:
        return self.audio.size / SR


def trim(clip: Clip, margin_ms: int = 25, rel: float = 0.015) -> Clip:
    """Cut leading and trailing near-silence so the producer controls every gap."""
    a = clip.audio
    if not a.size:
        return clip
    idx = np.flatnonzero(np.abs(a) > rel * float(np.abs(a).max()))
    if not idx.size:
        return Clip(a[:0])
    m = int(SR * margin_ms / 1000)
    lo, hi = max(0, int(idx[0]) - m), min(a.size, int(idx[-1]) + m)
    out = a[lo:hi].copy()
    n = min(int(SR * 0.008), out.size // 2)  # short fades remove clicks at the cut
    if n:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
    off, dur = lo / SR, out.size / SR
    words = [{"w": w["w"], "s": round(min(dur, max(0.0, w["s"] - off)), 3), "e": round(min(dur, max(0.0, w["e"] - off)), 3)}
             for w in clip.words]
    return Clip(out, words)


class TTSEngine:
    def __init__(self, backend: str = "auto"):
        self.requested = backend
        self.backend = "none"
        self.status = "not loaded"
        self._pipes: dict[str, object] = {}  # accent code -> Kokoro pipeline (shared model)
        self._reactions: dict[tuple[str, str], Clip] = {}
        self._lock = threading.Lock()

    def load(self) -> str:
        with self._lock:
            if self.backend != "none":
                return self.backend
            self.status = "loading…"
            if self.requested in ("auto", "kokoro"):
                try:
                    self._pipe("a")
                    self.backend = "kokoro"
                    self.status = f"Kokoro-82M ({self.device})"
                    return self.backend
                except Exception as e:  # not installed, or no network for the first download
                    log.warning("Kokoro unavailable: %s", e)
            if self.requested in ("auto", "say") and shutil.which("say"):
                self.backend, self.status = "say", "macOS say (Kokoro not available)"
                return self.backend
            self.status = "no TTS backend (transcript only)"
            return self.backend

    def _pipe(self, accent: str):
        if accent not in self._pipes:
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            import torch
            from kokoro import KPipeline  # type: ignore

            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
            first = next(iter(self._pipes.values()), None)
            self._pipes[accent] = KPipeline(lang_code=accent, repo_id="hexgrad/Kokoro-82M", device=self.device,
                                            model=first.model if first else True)  # type: ignore[attr-defined]
        return self._pipes[accent]

    def synth(self, text: str, voice: str, speaker: str, rate: float = 1.0) -> Clip:
        text = spoken(text)
        if self.backend == "kokoro":
            with self._lock:
                return trim(self._kokoro(text, voice, rate))
        if self.backend == "say":
            return trim(self._say(text, SAY_VOICES.get(speaker, "Samantha"), int(165 * rate)))
        raise RuntimeError("no TTS backend loaded")

    def _kokoro(self, text: str, voice: str, rate: float) -> Clip:
        parts, words, t0 = [], [], 0.0
        for r in self._pipe(voice[0])(text, voice=voice, speed=KOKORO_BASE_SPEED * rate):
            a = r.audio.detach().cpu().numpy().astype(np.float32).reshape(-1)
            for tok in r.tokens or []:
                if tok.start_ts is None or tok.end_ts is None:
                    continue
                if not re.search(r"\w", tok.text):  # punctuation belongs to the previous word
                    if words:
                        words[-1]["w"] += tok.text
                    continue
                words.append({"w": tok.text, "s": t0 + tok.start_ts, "e": t0 + tok.end_ts})
            parts.append(a)
            t0 += a.size / SR
        return Clip(np.concatenate(parts) if parts else np.zeros(0, np.float32), words)

    def reaction(self, text: str, voice: str, speaker: str) -> Clip:
        """A short listener reaction ("Right."), cut from a longer carrier sentence."""
        key = (text, voice)
        if key not in self._reactions:
            carrier = REACTIONS[text]
            if self.backend == "kokoro":
                with self._lock:
                    c = self._kokoro(carrier, voice, 1.0)
                n = len(text.split())
                if len(c.words) > n:
                    # cut midway through the pause between the reaction and the rest of the sentence
                    lo, hi = int(c.words[n - 1]["s"] * SR), int((c.words[n]["s"] + 0.05) * SR)
                    win = int(0.02 * SR)
                    env = np.convolve(np.abs(c.audio[lo:hi]), np.ones(win) / win, "same")
                    tail = int(0.4 * env.size)  # ignore the word itself when looking for the quietest point
                    c = Clip(c.audio[: lo + tail + int(np.argmin(env[tail:]))], c.words[:n])
                self._reactions[key] = trim(c)
            else:
                self._reactions[key] = self.synth(text, voice, speaker)
        return self._reactions[key]

    @staticmethod
    def _say(text: str, voice: str, wpm: int) -> Clip:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "t.wav"
            subprocess.run(["say", "-v", voice, "-r", str(wpm), "--file-format=WAVE", f"--data-format=LEI16@{SR}",
                            "-o", str(wav), text], check=True, capture_output=True)
            return Clip(sf.read(str(wav), dtype="float32")[0].reshape(-1))
