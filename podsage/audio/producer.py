"""Podcast producer: turns a script into a mixed and mastered episode.

  1. record   synthesise each turn as its own clip (TTS)
  2. edit     plan the timeline: every gap, overlap, reaction and music cue
  3. mix      ffmpeg: voice EQ and compression, level match, panning, music ducking
  4. master   ffmpeg: loudness to -16 LUFS, peak limiting, MP3 with chapters and tags

Steps 1-2 are plain Python so the edit can be unit-tested; ffmpeg only does the
signal processing. Every timing constant lives in ``EditRules``.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import music
from .tts import SR, Clip, TTSEngine

log = logging.getLogger("podsage.producer")


@dataclass(frozen=True)
class EditRules:
    """Timing in milliseconds. Ordinary turn gaps stay short for every learner; only the
    teaching pauses (key idea, think) are stretched by the learner's ``pause_scale``."""

    answer: int = 180          # reply to a question: people answer quickly
    statement: int = 300       # ordinary change of speaker
    eager: int = -90           # excited reply slightly overlaps the end of the previous line
    same_speaker: int = 380
    key_idea: int = 520        # let an important sentence land
    think: int = 2400          # "pause and predict": long enough to actually think
    think_max: int = 4000
    reaction_lead: int = 60    # a reaction starts just before the sentence it responds to ends
    music_lead: int = 3600     # theme alone before the first word
    bumper: int = 2300         # between chapters
    outro_under: int = 1500    # outro starts under the last line


RULES = EditRules()
REACTION_GAIN_DB = -7.0
EAGER = re.compile(r"(?i)^(oh|wait|whoa|ooh|no way|exactly|yes)\b")


def find_ffmpeg() -> str | None:
    if p := shutil.which("ffmpeg"):
        return p
    try:
        import imageio_ffmpeg  # bundled binary, no system install needed

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


# ------------------------------------------------------------------ 2. edit
def gap_ms(prev: dict, nxt: dict, pause_scale: float, r: EditRules = RULES) -> int:
    """Silence between two turns of one chapter, chosen by what the turns are doing."""
    if prev.get("beat") == "think":
        return int(min(r.think_max, r.think * (0.7 + 0.3 * pause_scale)))
    if prev.get("beat") == "key_idea":
        return int(r.key_idea * (0.6 + 0.4 * pause_scale))
    if prev["speaker"] == nxt["speaker"]:
        return r.same_speaker
    if EAGER.match(nxt["text"]):
        return r.eager
    return r.answer if prev["kind"] == "question" else r.statement


def reaction_time(clip: Clip) -> float | None:
    """When to overlay a reaction: the end of a sentence near the middle of the turn."""
    ends = [w["e"] for w in clip.words[:-1] if re.search(r"[.!?]$", w["w"])]
    ends = [e for e in ends if 1.5 < e < clip.seconds - 1.0]
    return min(ends, key=lambda e: abs(e - clip.seconds * 0.55)) if ends else None


def plan_timeline(segments: list[list[tuple[dict, Clip]]], pause_scale: float, reactions: dict | None = None,
                  r: EditRules = RULES) -> dict:
    """Place every clip and cue on one clock (seconds)."""
    t = r.music_lead / 1000
    turns, overlays, cues, chapters = [], [], [{"kind": "intro", "at": 0.0}], []
    for si, seg in enumerate(segments):
        if si and segments[si - 1][-1][0].get("beat") != "think":  # after a think pause, go straight to the answer
            cues.append({"kind": "bumper", "at": round(t + 0.15, 3)})
            t += r.bumper / 1000
        chapters.append(round(t if si else 0.0, 3))
        for ti, (turn, clip) in enumerate(seg):
            start = t
            turns.append({"segment": si, "turn": ti, "speaker": turn["speaker"], "kind": turn["kind"],
                          "start": round(start, 3), "end": round(start + clip.seconds, 3),
                          "words": [{"w": w["w"], "s": round(start + w["s"], 3), "e": round(start + w["e"], 3)} for w in clip.words],
                          "n_words": len(turn["text"].split())})
            rc = (reactions or {}).get((si, ti))
            if rc is not None and (at := reaction_time(clip)) is not None:
                overlays.append({"at": round(start + at - r.reaction_lead / 1000, 3), "clip": rc, "text": turn["reaction"],
                                 "speaker": "guest" if turn["speaker"] == "host" else "host", "turn_index": len(turns) - 1})
            t = start + clip.seconds
            if ti + 1 < len(seg):
                g = gap_ms(turn, seg[ti + 1][0], pause_scale, r) / 1000
            else:
                g = (gap_ms({**turn, "speaker": ""}, {"speaker": "-", "text": ""}, pause_scale, r) / 1000
                     if turn.get("beat") == "think" else 0.35)
            if turn.get("beat") == "think":
                cues.append({"kind": "think", "at": round(t + 0.1, 3)})
            turns[-1]["gap_after_ms"] = int(g * 1000)
            t += g
    cues.append({"kind": "outro", "at": round(max(0.0, t - r.outro_under / 1000), 3)})
    total = cues[-1]["at"] + len(music.cue("outro")) / SR
    return {"turns": turns, "overlays": overlays, "cues": cues, "chapters": chapters, "duration": round(total, 3)}


# ------------------------------------------------------------------ 3-4. mix and master
def _run(args: list[str]) -> str:
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"ffmpeg failed: {p.stderr[-800:]}")
    return p.stderr


def measure_loudness(ff: str, src: Path, af: str = "") -> dict:
    """Integrated loudness (LUFS), true peak (dBTP) and loudness range (EBU R128)."""
    chain = (af + "," if af else "") + "ebur128=peak=true:framelog=quiet"
    err = _run([ff, "-hide_banner", "-nostats", "-i", str(src), "-af", chain, "-f", "null", "-"])
    summary = err[err.rindex("Summary:"):]
    num = lambda label: float(re.search(label + r":\s+(-?[\d.]+|-?inf|nan)", summary).group(1))
    return {"lufs": num("I"), "peak": num("Peak"), "lra": num("LRA")}


VOICE_EQ = ("highpass=f=75,"                                        # remove rumble
            "equalizer=f=220:t=q:w=1.0:g=-1.5,"                     # less boxiness
            "equalizer=f=3500:t=q:w=1.2:g=1.5,"                     # a little presence
            "acompressor=threshold=-21dB:ratio=2.5:attack=8:release=140:makeup=1")  # even out level


def _stems(plan: dict, clips: list[Clip], out: Path) -> None:
    n = int(SR * plan["duration"]) + SR // 2
    voice = {"host": np.zeros(n, np.float32), "guest": np.zeros(n, np.float32)}
    for t, c in zip(plan["turns"], clips):
        i = int(t["start"] * SR)
        voice[t["speaker"]][i: i + c.audio.size] += c.audio
    g = 10 ** (REACTION_GAIN_DB / 20)
    for o in plan["overlays"]:
        i = int(o["at"] * SR)
        voice[o["speaker"]][i: i + o["clip"].audio.size] += g * o["clip"].audio
    bed = np.zeros((n, 2), np.float32)
    for c in plan["cues"]:
        y = music.cue(c["kind"])
        i = int(c["at"] * SR)
        bed[i: i + len(y)] += y[: n - i]
    for name, a in (("host", voice["host"]), ("guest", voice["guest"]), ("music", bed)):
        sf.write(str(out / f"{name}.wav"), a, SR, subtype="FLOAT")


def mix_and_master(ff: str, stems: Path, out: Path, meta: dict, chapters: list[tuple[float, float, str]]) -> dict:
    gains = {}
    for who in ("host", "guest"):  # level-match the two speakers after processing
        lufs = measure_loudness(ff, stems / f"{who}.wav", VOICE_EQ)["lufs"]
        gains[who] = 0.0 if not np.isfinite(lufs) else max(-18.0, min(18.0, -18.0 - lufs))
    graph = (
        f"[0:a]{VOICE_EQ},volume={gains['host']:.2f}dB,pan=stereo|c0=0.78*c0|c1=0.62*c0[h];"   # host slightly left
        f"[1:a]{VOICE_EQ},volume={gains['guest']:.2f}dB,pan=stereo|c0=0.62*c0|c1=0.78*c0[g];"  # guest slightly right
        "[h][g]amix=inputs=2:normalize=0,asplit=2[v][key];"
        "[2:a]volume=-9dB[m];"
        # the music drops automatically whenever someone speaks
        "[m][key]sidechaincompress=threshold=0.015:ratio=9:attack=60:release=700[duck];"
        "anoisesrc=color=pink:amplitude=0.0007:sample_rate=24000:seed=1,pan=stereo|c0=c0|c1=c0[room];"  # no dead-digital silence
        "[v][duck][room]amix=inputs=3:normalize=0:duration=first[mix]"
    )
    mixed = stems / "mix.wav"
    _run([ff, "-y", "-hide_banner", "-i", str(stems / "host.wav"), "-i", str(stems / "guest.wav"), "-i",
          str(stems / "music.wav"), "-filter_complex", graph, "-map", "[mix]", "-c:a", "pcm_f32le", str(mixed)])
    # -16 LUFS is the usual podcast target. A plain gain keeps the dynamics; the limiter only catches stray peaks.
    gain = max(-20.0, min(20.0, -16.0 - measure_loudness(ff, mixed)["lufs"]))
    master = f"volume={gain:.2f}dB,aresample=44100,alimiter=limit=0.79:attack=3:release=60:level=false"
    esc = lambda s: re.sub(r"([=;#\\\n])", r"\\\1", s)
    lines = [";FFMETADATA1"] + [f"{k}={esc(v)}" for k, v in meta.items()]
    for a, b, title in chapters:
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(a * 1000)}", f"END={int(b * 1000)}", f"title={esc(title)}"]
    (stems / "meta.txt").write_text("\n".join(lines))
    _run([ff, "-y", "-hide_banner", "-i", str(mixed), "-i", str(stems / "meta.txt"), "-map", "0:a", "-map_metadata", "1",
          "-map_chapters", "1", "-af", master, "-c:a", "libmp3lame", "-b:a", "128k", str(out)])
    done = measure_loudness(ff, out)
    return {"integrated_lufs": done["lufs"], "true_peak_dbtp": done["peak"], "loudness_range_lu": done["lra"], "speaker_gain_db": {k: round(v, 2) for k, v in gains.items()}}


class AudioProducer:
    def __init__(self, engine: TTSEngine, media_dir: Path):
        self.engine = engine
        self.media_dir = media_dir

    def render(self, script: dict, out_name: str) -> dict:
        backend = self.engine.load()
        if backend == "none":
            return {"available": False, "backend": "none", "reason": self.engine.status}
        ff = find_ffmpeg()
        if not ff:
            return {"available": False, "backend": backend, "reason": "ffmpeg not found (pip install imageio-ffmpeg)"}
        voices = {"host": script["host"]["voice"], "guest": script["guest"]["voice"]}
        segments, reactions = [], {}
        for si, seg in enumerate(script["segments"]):
            row = []
            for ti, t in enumerate(seg["turns"]):
                row.append((t, self.engine.synth(t["text"], voices[t["speaker"]], t["speaker"], t["rate"])))
                if t.get("reaction"):
                    other = "guest" if t["speaker"] == "host" else "host"
                    reactions[(si, ti)] = self.engine.reaction(t["reaction"], voices[other], other)
            segments.append(row)
        plan = plan_timeline(segments, script["production"]["pause_scale"], reactions)
        starts = plan["chapters"] + [plan["duration"]]
        chapters = [(starts[i], starts[i + 1], s["title"]) for i, s in enumerate(script["segments"])]
        meta = {"title": script["episode_title"], "artist": "PODSAGE", "album": "PODSAGE episodes", "genre": "Podcast",
                "comment": "Script and voices are AI-generated."}
        path = self.media_dir / f"{out_name}.mp3"
        with tempfile.TemporaryDirectory() as td:
            _stems(plan, [c for row in segments for _, c in row], Path(td))
            master = mix_and_master(ff, Path(td), path, meta, chapters)
        return {"available": True, "backend": backend, "file": path.name, "url": f"/media/{path.name}",
                "duration_s": plan["duration"], "turns": plan["turns"],
                "reactions": [{k: o[k] for k in ("at", "text", "speaker", "turn_index")} for o in plan["overlays"]],
                "chapters": [{"start": a, "title": c} for a, _, c in chapters],
                "metrics": {**podcast_metrics(plan), "mastering": master}}


def podcast_metrics(plan: dict) -> dict:
    """Automatic rendering measures. They describe the audio, not learning."""
    turns = plan["turns"]
    wpm = {}
    for who in ("host", "guest"):
        mine = [t for t in turns if t["speaker"] == who and t["n_words"] >= 4]
        if mine:  # the mean is weighted by words, so a few very short lines cannot distort it
            rates = [t["n_words"] / ((t["end"] - t["start"]) / 60) for t in mine]
            overall = sum(t["n_words"] for t in mine) / (sum(t["end"] - t["start"] for t in mine) / 60)
            wpm[who] = {"mean": round(overall, 1), "std": round(float(np.std(rates)), 1)}
    changes = [a["gap_after_ms"] for a, b in zip(turns, turns[1:]) if a["segment"] == b["segment"] and a["speaker"] != b["speaker"]]
    speech = sum(t["end"] - t["start"] for t in turns)
    return {
        "speaking_rate_wpm": wpm,
        "speaking_rate_variance": round(float(np.mean([v["std"] ** 2 for v in wpm.values()])), 1) if wpm else None,
        "turn_gap_ms_median": float(np.median(changes)) if changes else None,
        "overlapping_turns": sum(g < 0 for g in changes),
        "listener_reactions": len(plan["overlays"]),
        "think_pauses": sum(c["kind"] == "think" for c in plan["cues"]),
        "speech_seconds": round(speech, 1),
        "speech_share": round(speech / max(1e-6, plan["duration"]), 3),
        "turns": len(turns),
    }
