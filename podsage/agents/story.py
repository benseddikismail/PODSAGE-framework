"""Story-Generation Module.

Receives the council's pedagogical brief, verified claims, supporting passages
and learner constraints, and generates several candidates with controlled
variation in narrative form, perspective, characters, analogy, emotional
framing, causal density and explanation depth.
"""
from __future__ import annotations

import asyncio
import random

from ..llm import LLM
from ..schemas import FICTIONAL_FORMS, StoryOut

FORM_GUIDE = {
    "everyday_analogy": "a short story set in everyday life where a familiar situation is the analogy for the concept",
    "character_adventure": "a fictional adventure with a small cast whose quest requires understanding the concept",
    "socratic_dialogue": "a dialogue in which a curious learner character reasons step by step with a mentor",
    "historical_discovery": "the true story of how people discovered or figured out the idea (only facts from the claims)",
    "realistic_case": "a realistic case about an ordinary person in a plausible situation, with no invented facts",
    "direct_explanation": "a clear, direct explanation with concrete examples (no fictional plot)",
}
FRAMINGS = ["curiosity", "gentle suspense", "wonder", "humor", "empathy"]
PERSPECTIVES = ["third person", "first person", "second person ('you')"]
DENSITY = {
    "low": "Explain one cause-effect link at a time, with breathing room between them.",
    "medium": "Make the main cause-effect links explicit with words like because, so, therefore.",
    "high": "Make every step of the causal chain explicit (because / so / which means / therefore).",
}


def variation_specs(brief: dict, n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    forms = [brief["narrative_form"]] + [f for f in brief.get("alternative_forms", []) if f != brief["narrative_form"]]
    if not brief.get("safety", {}).get("fiction_allowed", True):
        forms = [f for f in forms if f not in FICTIONAL_FORMS] or ["realistic_case", "direct_explanation"]
    depth = brief["explanation_depth"]
    specs = []
    for i in range(n):
        form = forms[i % len(forms)] if i < len(forms) else forms[0]
        specs.append({
            "id": f"S{i + 1}",
            "form": form,
            "perspective": PERSPECTIVES[0] if i == 0 else rng.choice(PERSPECTIVES),
            "framing": ("humor" if brief["delivery"].get("humor") else "curiosity") if i == 1 else FRAMINGS[(i + seed) % 4],
            "causal_density": ["medium", "high", "low"][i % 3] if depth != "intro" else ["high", "medium", "medium"][i % 3],
            "depth": depth,
            "analogy_domain": brief["analogy_domain"],
        })
    return specs


SYSTEM = ("You are PODSAGE's Story-Generation Module: an educational storyteller who writes accurate, engaging, learner-adapted "
          "stories. Every narrative element must serve a learning function. State facts only from the verified claims.")


class StoryAgent:
    def __init__(self, llm: LLM):
        self.llm = llm

    def _prompt(self, brief: dict, claims: list[dict], spec: dict, learner_summary: str, target_words: int,
                memories: list[str]) -> str:
        d = brief["delivery"]
        claims_txt = "\n".join(f"[{c['id']}] {c['text']}" for c in claims)
        elements = "\n".join(f"- {e['element']} → {e['learning_function']}" for e in brief["narrative_elements"])
        g = d["target_reading_grade"]
        sent_len = 10 if g <= 4 else 13 if g <= 6 else 16 if g <= 9 else 20
        constraints = [
            f"reading grade about {g}: average sentence under {sent_len} words"
            + (", everyday words a child knows" if g <= 6 else ""),
            f"about {target_words} words",
            f"draw analogies from {spec['analogy_domain']}",
        ]
        if d["define_terms"]:
            constraints.append("define each technical term in plain words the first time it appears")
        if d.get("dyslexia_friendly"):
            constraints.append("short sentences and short paragraphs")
        safety = brief.get("safety", {})
        fiction_rule = ("Fictional characters/events are allowed only as scaffolding; list them in fictional_elements."
                        if safety.get("fiction_allowed", True) else
                        "This is a safety-critical topic: do NOT invent events or characters' outcomes; use a realistic case or direct explanation.")
        mem = f"\nWHAT WORKED BEFORE FOR THIS LEARNER: {'; '.join(memories)}" if memories else ""
        return (
            f"TOPIC: {brief['topic']}\nLEARNER: {learner_summary}{mem}\n\nPEDAGOGICAL BRIEF\n"
            f"- Big idea: {brief['big_idea']}\n- Objectives: {'; '.join(brief['learning_objectives'])}\n"
            f"- Misconceptions to correct: {'; '.join(brief['misconceptions']) or 'none'}\n"
            f"- Strategy: {brief['strategy']}. Include this prediction pause before the reveal: \"{brief['prediction_prompt']}\"\n"
            f"- Analogy: {brief['analogy']} ({brief['analogy_mapping']})\n- Narrative elements and their learning functions:\n{elements}\n"
            f"- Avoid: {'; '.join(brief['avoid'])}\n\nVERIFIED CLAIMS (the only facts you may state; cite ids in claim_ids_used):\n{claims_txt}\n\n"
            f"VARIATION SPEC: form = {FORM_GUIDE[spec['form']]}; perspective = {spec['perspective']}; emotional framing = "
            f"{spec['framing']}; depth = {spec['depth']}. {DENSITY[spec['causal_density']]}\n"
            f"CONSTRAINTS: {'; '.join(constraints)}.\n{fiction_rule}\n"
            "Include one short 'how do we know?' moment that points to the evidence (an observation or experiment), "
            "and keep invented events clearly separate from the facts.\n"
            "Write the story as 5-8 paragraphs that together reach the word count, one list item per paragraph: no headings, markdown, LaTeX, or bracketed labels; write formulas "
            "in words. Mark the prediction pause with the question itself. End with a one-sentence takeaway."
        )

    async def _write(self, prompt: str, fallback, target_words: int, temperature: float, seed: int) -> dict:
        """One draft; a draft under half the requested length is written once more."""
        for attempt in range(2):
            out = await self.llm.json("story", SYSTEM, prompt, StoryOut, fallback, max_tokens=int(target_words * 2.2) + 350,
                                      temperature=temperature, seed=seed + 50 * attempt)
            d = out.model_dump()
            d["text"] = "\n\n".join(p.strip() for p in d.pop("paragraphs") if p.strip())
            if self.llm.backend != "ollama" or len(d["text"].split()) >= target_words * 0.5:
                break
        return d

    async def generate(self, brief: dict, claims: list[dict], learner_summary: str, n: int, target_words: int,
                       memories: list[str] | None = None, seed: int = 0) -> list[dict]:
        specs = variation_specs(brief, n, seed)

        async def one(i: int, spec: dict) -> dict:
            prompt = self._prompt(brief, claims, spec, learner_summary, target_words, memories or [])
            out = await self._write(prompt, lambda: self._fallback(brief, claims, spec, target_words), target_words, 0.8, 300 + i)
            return {"id": spec["id"], "spec": spec, **out}

        return list(await asyncio.gather(*(one(i, s) for i, s in enumerate(specs))))

    async def revise(self, story: dict, issues: list[dict], brief: dict, claims: list[dict], learner_summary: str,
                     target_words: int) -> dict:
        issues_txt = "\n".join(f"- [{i['severity']}] {i['type']}: {i['description']} (fix: {i['fix']}) — re: {i['target']}"
                               for i in issues) or "- tighten factual accuracy"
        prompt = (
            self._prompt(brief, claims, story["spec"], learner_summary, target_words, [])
            + f"\n\nREVISE THIS DRAFT, fixing every issue the Evidence Council raised, and keep what works:\n"
            f"ISSUES:\n{issues_txt}\n\nDRAFT:\n\"\"\"\n{story['text']}\n\"\"\""
        )
        out = await self._write(prompt, lambda: self._fallback(brief, claims, story["spec"], target_words, revised=True), target_words, 0.5, 700)
        rid = story["id"].split("r")[0] + f"r{story['id'].count('r') + 1}"
        return {"id": rid, "spec": story["spec"], "revised_from": story["id"], **out}

    @staticmethod
    def _fallback(brief: dict, claims: list[dict], spec: dict, target_words: int, revised: bool = False) -> StoryOut:
        """Template story that only restates verified claims (used without a model)."""
        topic = brief["topic"]
        dom = spec["analogy_domain"]
        fiction = spec["form"] in FICTIONAL_FORMS
        name = "Sam" if spec["id"].startswith("S1") else "Ria"
        paras = []
        if fiction:
            paras.append(f"{name} loved {dom}, but one afternoon a question would not go away: how does {topic} actually work?")
            paras.append(brief["prediction_prompt"])
        else:
            paras.append(f"Here is how {topic} works, step by step.")
        for i, c in enumerate(claims[:6]):
            lead = ["First,", "Next,", "Because of that,", "This means", "Also,", "Finally,"][i]
            txt = c["text"][0].lower() + c["text"][1:] if lead.endswith(",") else c["text"]
            paras.append(f"{lead} {txt}")
        if brief["misconceptions"]:
            paras.append(f"Many people think: \"{brief['misconceptions'][0]}\". The evidence above shows why that is not the whole story.")
        if fiction:
            paras.append(f"{name} smiled. It was a bit like {dom}: each step set up the next one.")
        paras.append(f"Takeaway: {brief['big_idea']}")
        return StoryOut(
            title=f"{'The Puzzle of ' if fiction else ''}{topic.title()}",
            paragraphs=(paras + ["Think about which step surprised you most."] * 4)[: max(4, min(9, len(paras)))],
            claim_ids_used=[c["id"] for c in claims[:6]],
            fictional_elements=[f"{name} (a fictional learner)"] if fiction else [],
            analogy_mappings=[brief.get("analogy_mapping", "")],
        )
