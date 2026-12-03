"""Adaptive Podcast-Rendering Agent: writes the conversation and its direction.

The LLM decides what each moment is *for* (a key idea, a pause to predict, a
listener reaction). Code turns those decisions into speaking rates and, in
audio/producer.py, into milliseconds. Earlier versions asked the LLM for pause
lengths directly; it gave almost every turn a long one, which made the two
speakers sound as if they were reading in separate rooms.
"""
from __future__ import annotations

import asyncio
import re

from ..llm import LLM
from ..schemas import ScriptOut, Turn
from ..textutils import STOPWORDS, sentences, term_set, words

# A fixed cast keeps names, roles and voices consistent across episodes.
CAST = {"host": {"name": "Theo", "role": "curious host"}, "guest": {"name": "Ella", "role": "explainer"}}

STAGE_DIRECTION = re.compile(
    r"\s*[\[(][^\])]{0,40}\b(music|sfx|sound|laugh\w*|chuckl\w*|giggl\w*|sigh\w*|pause\w*|smil\w*|beat|whisper\w*|"
    r"excited\w*|gently|softly|clears throat|intro|outro)\b[^\])]{0,40}[\])]\s*", re.I)
FILLER_START = re.compile(r"^(mm+-?hmm+|uh-?huh|hmm+)[.,!]?\s+", re.I)

SYSTEM = (
    "You write PODSAGE, an educational podcast with two regular voices. THEO (host) is curious and a little impulsive: "
    "he asks what the listener is wondering, guesses, and is sometimes wrong. ELLA (guest) explains: warm, concrete, one "
    "idea at a time. They are friends. They respond to what the other just said; they never lecture at each other."
)
RULES = (
    "HOW IT SHOULD SOUND\n"
    "- Spoken English: contractions, short sentences, and turns of very different lengths (some 3-8 words, most 12-35, never over 55).\n"
    "- Each turn reacts to the previous one before adding something new. Don't open every turn with 'Right', 'Exactly' or 'So'.\n"
    "- Theo makes ONE believable wrong guess (use the misconception if given) and Ella kindly sorts it out.\n"
    "- Ella builds the idea as a chain: this happens, so that happens. One running example throughout.\n"
    "- No 'welcome back', no 'in this episode', no praise like 'great question', no summaries of what you will say.\n"
    "STRUCTURE\n"
    "- Opening: straight into the puzzle from the story. Then a few turns that make the listener care. Then Ella's prediction question; the show goes quiet so the listener can think.\n"
    "- Explanation: the answer, then the mechanism step by step, with Theo's wrong guess and its correction.\n"
    "- Recap: the idea in plain words and how we know it. Then Ella's invitation to explain it to someone.\n"
    "EXAMPLE OF THE STYLE (different topic)\n"
    "host: Okay, this bugged me all morning. My metal spoon was freezing, but the wooden one next to it? Fine. Same drawer!\n"
    "guest: Ha. And if I told you they were exactly the same temperature?\n"
    "host: No. I touched them.\n"
    "guest: You did. But your hand isn't a thermometer. It notices how fast heat is leaving you. Metal pulls it away quickly, wood doesn't.\n"
)


class PodcastAgent:
    def __init__(self, llm: LLM, host_voice: str, guest_voice: str):
        self.llm = llm
        self.voices = {"host": host_voice, "guest": guest_voice}

    async def generate(self, story: dict, brief: dict, claims: list[dict], learner_summary: str, n: int) -> list[dict]:
        d = brief["delivery"]
        target = int({"intro": 420, "intermediate": 500, "advanced": 600}[brief["explanation_depth"]] * d["length_scale"])
        claims_txt = "\n".join(f"[{c['id']}] {c['text']}" for c in claims)
        tones = ["warm and curious", "lively and playful", "calm and precise"]

        async def one(i: int) -> dict:
            mis = (brief.get("misconceptions") or ["none given"])[0]
            prompt = (
                f"LISTENER: {learner_summary}\nTOPIC: {brief['topic']}\nMISCONCEPTION: {mis}\n"
                f"STORY (title: {story['title']}):\n\"\"\"\n{story['text']}\n\"\"\"\nVERIFIED CLAIMS:\n{claims_txt}\n\n{RULES}"
                f"- reaction: on about {max(2, round(d['backchannel_max_ratio'] * 14))} of the longer turns, what the other person murmurs "
                "while listening; leave it empty on all others.\n"
                f"- {'One light, friendly joke is welcome.' if d['humor'] else 'No jokes.'}"
                f"{' Explain each technical word the first time it is used.' if d['define_terms'] else ''}\n"
                f"LENGTH: about {target} words in total. TONE: {tones[i % 3]}.\n"
                "State no facts beyond the story and the claims. Plain words only: no markdown, symbols, formulas or stage directions."
            )
            out = await self.llm.json("podcast_writer", SYSTEM, prompt, ScriptOut,
                                      lambda: self._fallback(story, brief, claims),
                                      max_tokens=int(target * 3.4) + 600, temperature=0.8, seed=100 + i)
            return self.produce({**self._chapters(out, brief), "id": f"P{i + 1}", "style": tones[i % 3]}, brief, claims)

        return list(await asyncio.gather(*(one(i) for i in range(n))))

    @staticmethod
    def _chapters(o: ScriptOut, brief: dict) -> dict:
        def turn(who: str, text: str, beat: str = "none") -> dict:
            return {"speaker": who, "text": text, "reaction": "", "beat": beat}

        def turns(ts: list[Turn], allow_key: bool) -> list[dict]:
            return [{"speaker": t.speaker, "text": t.text, "reaction": t.reaction,
                     "beat": "key_idea" if allow_key and t.key_idea and t.speaker == "guest" else "none"} for t in ts]
        # The thinking pause and the closing invitation are teaching requirements, so repair them if the model skips one.
        puzzle = [turn("host", o.theo_opening_line), *turns(o.puzzle_turns, False)]
        ask = o.ella_prediction_question
        if "?" in ask and len(ask.split()) >= 4:
            puzzle.append(turn("guest", ask, "think"))
        elif puzzle[-1]["text"].rstrip().endswith("?"):  # already asked one turn early
            puzzle[-1]["beat"] = "think"
        else:
            p = brief["prediction_prompt"]
            puzzle.append(turn("guest", p if "?" in p else f"Before we go on, what do you think explains {brief['topic']}?", "think"))
        close = o.ella_closing_invitation
        if len(close.split()) < 4:
            close = "Now it's your turn. Try explaining this to someone you know, in your own words."
        return {"episode_title": o.episode_title, "segments": [
            {"title": "The puzzle", "turns": puzzle},
            {"title": "How it works", "turns": turns(o.explanation_turns, True)},
            {"title": "What to remember", "turns": [*turns(o.recap_turns, True), turn("guest", close)]}]}

    def produce(self, script: dict, brief: dict, claims: list[dict]) -> dict:
        """Clean the draft and attach learner-adapted direction (rate, beats, reactions)."""
        d = brief["delivery"]
        vocab = list(dict.fromkeys([t.lower() for t in brief["key_terms"]] +
                                   [w for c in claims for w in words(c["text"]) if len(w) >= 7 and w not in STOPWORDS]))
        sets = {v: term_set(v) for v in vocab}
        seen: set[str] = set()
        total = sum(len(s["turns"]) for s in script["segments"])
        max_reactions = max(1, round(d["backchannel_max_ratio"] * total))
        reactions = key_ideas = 0
        last_reaction = -9
        segments, i = [], 0
        for seg in script["segments"]:
            turns = []
            for t in seg["turns"][: d["segment_max_turns"] + 4]:
                text = FILLER_START.sub("", STAGE_DIRECTION.sub(" ", t["text"]).strip())
                if not re.search(r"\w", text):
                    continue
                text = text[0].upper() + text[1:]
                ts = term_set(text)
                new = [v for v in vocab if v not in seen and sets[v] and sets[v] <= ts]
                seen |= set(new)
                n = len(text.split())
                beat = t["beat"]
                if beat == "key_idea":
                    key_ideas += 1
                    beat = "key_idea" if key_ideas <= 3 else "none"
                reaction = t["reaction"]
                if reaction and (beat == "think" or n < 18 or len(sentences(text)) < 2 or reactions >= max_reactions or i - last_reaction < 2):
                    reaction = ""  # needs a sentence break to sit on, and must stay occasional
                if reaction:
                    reactions, last_reaction = reactions + 1, i
                turns.append({
                    "speaker": t["speaker"], "text": text, "kind": "question" if text.rstrip("\"' ").endswith("?") else "line",
                    "reaction": reaction, "beat": beat, "new_terms": new[:3],
                    "rate": round(d["speaking_rate"] * (0.95 if new and d["define_terms"] else 1.0), 3),
                })
                i += 1
            if turns:
                segments.append({"title": seg["title"], "turns": turns})
        # Small models often leave reactions empty; add neutral ones to the longest explanations, spaced apart.
        flat = [t for s in segments for t in s["turns"]]
        fill = iter(["Right.", "Okay.", "Yeah.", "I see.", "Right.", "Okay."])
        for k in sorted(range(len(flat)), key=lambda k: -len(flat[k]["text"].split())):
            t = flat[k]
            if reactions >= max_reactions:
                break
            near = any(flat[j]["reaction"] for j in range(max(0, k - 1), min(len(flat), k + 2)))
            if (t["speaker"] == "guest" and not near and t["beat"] != "think" and len(t["text"].split()) >= 18
                    and len(sentences(t["text"])) >= 2):
                t["reaction"] = next(fill, "Right.")
                reactions += 1
        n_words = sum(len(t["text"].split()) for s in segments for t in s["turns"])
        return {
            "id": script["id"], "style": script.get("style"), "episode_title": script["episode_title"],
            "host": {**CAST["host"], "voice": self.voices["host"]}, "guest": {**CAST["guest"], "voice": self.voices["guest"]},
            "segments": segments,
            "production": {"speaking_rate": d["speaking_rate"], "pause_scale": d["pause_scale"], "reactions": reactions,
                           "words": n_words, "est_minutes": round(n_words / (150 * d["speaking_rate"]), 2),
                           "transcript_first": d["transcript_first"]},
        }

    @staticmethod
    def _fallback(story: dict, brief: dict, claims: list[dict]) -> ScriptOut:
        """Template conversation that restates verified claims (no model needed)."""
        T = lambda who, text, key=False: Turn(speaker=who, text=text, key_idea=key, reaction="")
        topic, ask = brief["topic"], ["So where does it start?", "Okay, and then what?", "Why does that matter?", "Is there more to it?"]
        q = brief["prediction_prompt"]
        return ScriptOut(
            episode_title=f"The puzzle of {topic}",
            theo_opening_line=" ".join(sentences(story["text"])[:2]) or f"I keep wondering about {topic}.",
            puzzle_turns=[T("guest", "It's a good one to puzzle over.")],
            ella_prediction_question=q if q.rstrip().endswith("?") else f"What do you think makes {topic} happen?",
            explanation_turns=[t for j, c in enumerate(claims[:4]) for t in (T("host", ask[j]), T("guest", c["text"], j == 0))],
            recap_turns=[T("host", "Give me the short version."), T("guest", brief["big_idea"], True)],
            ella_closing_invitation=f"Now try explaining {topic} to someone you know.")
