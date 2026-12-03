"""Theme music, synthesised in code so there is nothing to license or download.

A soft electric-piano sound (a few decaying harmonics) plays a four-chord loop
with a light reverb. One theme is cut into an intro, a bumper between chapters,
a quiet pad for "pause and think" moments, and an outro that resolves.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

SR = 24000
BEAT = 60 / 88
CHORDS = {"C": [48, 64, 67, 71, 74], "Am": [45, 60, 64, 67, 71], "F": [41, 57, 60, 64, 67], "G": [43, 59, 62, 65, 69]}


def _note(midi: int, dur: float, vel: float) -> np.ndarray:
    f = 440 * 2 ** ((midi - 69) / 12)
    t = np.arange(int(SR * dur)) / SR
    decay = 1.1 + (midi - 40) * 0.035
    sig = np.sin(2 * np.pi * f * t) * np.exp(-decay * t)
    sig += 0.28 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-2.2 * decay * t)
    sig += 0.08 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-4 * decay * t)
    return vel * sig * np.minimum(1, t / 0.012) * np.minimum(1, (dur - t) / 0.08)


def _reverb(x: np.ndarray, wet: float = 0.22) -> np.ndarray:
    """Stereo reverb: convolution with two independent decaying noise tails."""
    rng = np.random.default_rng(3)
    n = int(SR * 1.4)
    env = np.exp(-4.5 * np.arange(n) / SR)
    size = 1 << int(np.ceil(np.log2(len(x) + n)))
    X = np.fft.rfft(x, size)
    out = []
    for _ in range(2):
        tail = np.convolve(rng.standard_normal(n) * env, np.ones(6) / 6, "same")  # darken the tail
        w = np.fft.irfft(X * np.fft.rfft(tail, size), size)[: len(x) + n]
        out.append(np.pad(x, (0, n)) + wet * w * (np.abs(x).max() / (np.abs(w).max() + 1e-9)))
    return np.stack(out, axis=1)


def _render(events: list[tuple[float, int, float, float]], dur: float) -> np.ndarray:
    buf = np.zeros(int(SR * (dur + 2.5)))
    for start, midi, length, vel in events:
        s = _note(midi, length, vel)
        i = int(start * SR)
        buf[i: i + s.size] += s[: buf.size - i]
    y = _reverb(buf)
    return (0.5 * y / np.abs(y).max()).astype(np.float32)


def _bars(names: list[str], arpeggio: bool = True) -> tuple[list, float]:
    ev, t = [], 0.0
    for name in names:
        bass, *top = CHORDS[name]
        ev.append((t, bass, BEAT * 4, 0.8))
        for k, m in enumerate(top):
            ev.append((t + 0.015 * k, m, BEAT * 3.6, 0.34))
        if arpeggio:
            for k, m in enumerate([top[0], top[2], top[3], top[2]]):
                ev.append((t + BEAT * (k + 0.5), m + 12, BEAT * 1.6, 0.26))
        t += BEAT * 4
    return ev, t


def _fade(y: np.ndarray, secs: float) -> np.ndarray:
    n = min(len(y), int(SR * secs))
    y = y.copy()
    y[-n:] *= np.linspace(1, 0, n, dtype=np.float32)[:, None] ** 2
    return y


@lru_cache(maxsize=8)
def cue(kind: str) -> np.ndarray:
    """Return a stereo cue: intro | bumper | think | outro."""
    if kind == "intro":
        ev, d = _bars(["C", "Am", "F", "G"])
        return _fade(_render(ev, d)[: int(SR * 11)], 4.0)
    if kind == "bumper":
        ev, d = _bars(["F", "C"])
        return _fade(_render(ev[:8], 2.6)[: int(SR * 3.4)], 1.8)
    if kind == "think":
        ev, d = _bars(["Am"], arpeggio=False)
        return _fade(0.6 * _render(ev, d)[: int(SR * 4.2)], 2.2)
    ev, d = _bars(["F", "G"])
    last = [(d + 0.02 * k, m, 4.5, 0.5) for k, m in enumerate(CHORDS["C"])]
    return _fade(_render(ev + last, d + 4.5)[: int(SR * (d + 5.5))], 2.5)
