"""Tests for the podcast edit: no TTS model needed, clips are short tones."""
import numpy as np
import pytest

from podsage.audio import producer as P
from podsage.audio.tts import SR, Clip, spoken, trim


def clip(secs, words=()):
    t = np.arange(int(SR * secs)) / SR
    return Clip((0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), list(words))


def turn(who, text="Some words here.", kind="line", beat="none", reaction=""):
    return {"speaker": who, "text": text, "kind": kind, "beat": beat, "reaction": reaction, "rate": 1.0}


def test_gap_depends_on_what_the_turns_are_doing():
    g = lambda a, b, scale=1.0: P.gap_ms(a, b, scale)
    question, answer = turn("host", "Why?", kind="question"), turn("guest", "Because of gravity.")
    assert g(question, answer) < g(answer, question) < g(turn("guest", beat="key_idea"), question) < g(turn("guest", beat="think"), answer)
    assert g(answer, turn("host", "Oh, that's odd.")) < 0  # eager replies overlap slightly
    # a novice gets longer teaching pauses, but the conversation itself does not slow down
    assert g(turn("guest", beat="think"), answer, 1.8) > g(turn("guest", beat="think"), answer, 1.0)
    assert g(question, answer, 1.8) == g(question, answer, 1.0)


def test_timeline_places_reactions_chapters_and_cues():
    words = [{"w": "One.", "s": 0.2, "e": 2.9}, {"w": "Two.", "s": 3.2, "e": 5.8}]
    rx = clip(0.5)
    segs = [[(turn("host"), clip(2)), (turn("guest", beat="think"), clip(2))],
            [(turn("guest", reaction="Right."), clip(6, words))], [(turn("host"), clip(2))]]
    plan = P.plan_timeline(segs, 1.0, {(1, 0): rx})
    assert plan["turns"][0]["start"] == pytest.approx(P.RULES.music_lead / 1000)
    starts = [t["start"] for t in plan["turns"]]
    assert starts == sorted(starts) and len(plan["chapters"]) == 3
    o = plan["overlays"][0]
    assert o["speaker"] == "host" and o["at"] == pytest.approx(plan["turns"][2]["start"] + 2.9 - 0.06, abs=0.01)
    kinds = [c["kind"] for c in plan["cues"]]
    assert kinds == ["intro", "think", "bumper", "outro"]  # no bumper over the thinking pause
    assert P.podcast_metrics(plan)["think_pauses"] == 1


def test_trim_and_spoken():
    a = np.concatenate([np.zeros(SR), clip(1).audio, np.zeros(SR)])
    c = trim(Clip(a, [{"w": "x", "s": 1.1, "e": 1.9}]))
    assert 0.95 < c.seconds < 1.15 and 0.0 < c.words[0]["s"] < 0.2
    assert spoken("CO2 + H2O → sugar") == "C O two plus H two O becomes sugar"


@pytest.mark.skipif(P.find_ffmpeg() is None, reason="ffmpeg not available")
def test_mix_hits_loudness_target_and_keeps_chapters(tmp_path):
    segs = [[(turn("host"), clip(5)), (turn("guest"), clip(5))], [(turn("host"), clip(5))]]
    plan = P.plan_timeline(segs, 1.0)
    P._stems(plan, [c for s in segs for _, c in s], tmp_path)
    m = P.mix_and_master(P.find_ffmpeg(), tmp_path, tmp_path / "out.mp3", {"title": "T; x=1"}, [(0, 8, "A"), (8, plan["duration"], "B")])
    assert abs(m["integrated_lufs"] + 16) < 1.0 and m["true_peak_dbtp"] < -1.0
    info = P.subprocess.run([P.find_ffmpeg(), "-i", str(tmp_path / "out.mp3")], capture_output=True, text=True).stderr
    assert info.count("Chapter #") == 2 and "T; x=1" in info


def test_script_always_has_one_think_pause_and_a_closing_invitation():
    from podsage.agents.podcast import PodcastAgent
    from podsage.schemas import ScriptOut, Turn
    T = lambda who, text: Turn(speaker=who, text=text, reaction="", key_idea=True)
    d = {"speaking_rate": 1.0, "pause_scale": 1.0, "segment_max_turns": 8, "backchannel_max_ratio": 0.3, "humor": True,
         "define_terms": True, "transcript_first": False, "length_scale": 1.0}
    brief = {"topic": "flight", "prediction_prompt": "What holds a plane up?", "key_terms": ["lift"], "delivery": d}
    long = "Air moves over the wing and the wing turns it downwards. That push back on the wing is what we call lift, and it holds the plane up."
    for early, slot in (("So what holds it up?", "..."), ("It is odd.", "..."), ("It is odd.", "What do you think holds it up?")):
        o = ScriptOut(episode_title="t", theo_opening_line="Planes are heavy.", puzzle_turns=[T("guest", early)], ella_prediction_question=slot,
                      explanation_turns=[T("host", "Okay."), T("guest", long)], recap_turns=[T("guest", "Lift.")], ella_closing_invitation="")
        agent = PodcastAgent(None, "am_michael", "af_heart")
        sc = agent.produce({**agent._chapters(o, brief), "id": "P1"}, brief, [{"id": 1, "text": "Lift holds planes up."}])
        turns = [t for s in sc["segments"] for t in s["turns"]]
        assert [t["beat"] for t in turns].count("think") == 1
        assert next(t for t in turns if t["beat"] == "think")["text"].endswith("?")
        assert turns[0]["speaker"] == "host" and "your turn" in turns[-1]["text"]
        assert next(t for t in turns if t["text"] == long)["reaction"]  # empty reactions are filled on long explanations
