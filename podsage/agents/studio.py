"""PODSAGE Studio: learners create their own story or podcast explanation
(learning-by-teaching / self-explanation). The council's grounding and judge
roles give feedback; creations go to the moderation queue before sharing."""
from __future__ import annotations

from ..llm import LLM
from ..schemas import StudioFeedback
from ..storage.vectorstore import SourceStore
from ..textutils import readability, support
from . import safeguards


class Studio:
    def __init__(self, llm: LLM, store: SourceStore):
        self.llm = llm
        self.store = store

    async def review(self, concept: str, text: str, claims: list[dict], learner_summary: str) -> dict:
        clean, n_pii = safeguards.scrub_pii(text)
        if not claims:
            passages = self.store.search(concept, k=5)
            claims = [{"id": i + 1, "text": p.text[:300], "citation": {"title": p.title, "url": p.url}}
                      for i, p in enumerate(passages)]
        coverage = [{"claim": c["text"], "support": support(c["text"], clean)} for c in claims[:6]]
        audit = safeguards.factual_support_report(clean, claims, [], [concept])

        def fb() -> StudioFeedback:
            cov = sum(1 for c in coverage if c["support"] >= 0.4) / max(1, len(coverage))
            return StudioFeedback(
                accuracy=max(1, min(5, 5 - round(4 * audit["unsupported_rate"]))),
                clarity=4 if readability(clean)["avg_sentence_len"] < 22 else 3,
                completeness=max(1, min(5, 1 + round(4 * cov))), misconceptions=[],
                strengths=["You put the idea in your own words."],
                suggestions=[f"Mention: {c['claim'][:90]}" for c in coverage if c["support"] < 0.4][:2],
            )
        claims_txt = "\n".join(f"- {c['text']}" for c in claims[:6])
        fbk = await self.llm.json(
            "studio", "You are the Evidence Council reviewing a learner-created explanation (learning by teaching). "
            "Be encouraging, specific and accurate.",
            f"LEARNER: {learner_summary}\nCONCEPT: {concept}\nVERIFIED CLAIMS:\n{claims_txt}\n\nLEARNER'S EXPLANATION:\n\"\"\"\n{clean[:3000]}\n\"\"\"\n"
            "Score accuracy, clarity and completeness 1-5, list misconceptions (if any), 2 strengths and 2 concrete suggestions.",
            StudioFeedback, fb, max_tokens=500, temperature=0.3)
        out = fbk.model_dump()
        out.update(claim_coverage=coverage, pii_removed=n_pii, unsupported_sentences=audit["unsupported_sentences"],
                   quality=round((fbk.accuracy + fbk.clarity + fbk.completeness) / 15, 3))
        return {"text": clean, "feedback": out}
