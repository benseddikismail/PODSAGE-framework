"""Evidence Council: the principal reasoning and grounding component.

Implemented as a reusable LangGraph subgraph with two entry tasks:

  plan:  ground -> independent_review -> debate -> consensus -> chair_brief
         -> adversarial_review -> safety_review
  judge: judge_independent -> pairwise_check -> adversarial_critique -> decide

STORM-style multi-perspective research is applied to pedagogical planning:
role-specialised members first examine the topic independently, then hold a
limited debate, and a ReConcile-style confidence-weighted vote produces the
consensus that the council chair turns into a pedagogical brief.
"""
from __future__ import annotations

import asyncio
import operator
import random
import statistics
from collections import defaultdict
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from ..llm import LLM
from ..retrieval import Retriever
from ..schemas import (
    DEPTHS, FICTIONAL_FORMS, NARRATIVE_FORMS, AdversarialReport, BriefDraft, ClaimSet,
    ClaimVerification, DebateVote, ExtractedClaim, Issue, JudgeScore, MemberView, NarrativeElement,
    PairwiseChoice, ScriptJudge,
)
from ..textutils import (
    concept_name, dedupe, readability, sentences, support, term_set, truncate_words,
)
from . import safeguards

ROLE_BRIEFS = {
    "domain_expert": (
        "You are the Domain Expert on PODSAGE's Evidence Council. Verify concepts and factual claims. Flag the id "
        "of any claim that is wrong, misleading, or not supported by its passage. Name prerequisite concepts and "
        "the most common learner misconceptions about this topic."
    ),
    "pedagogy": (
        "You are the Pedagogical Agent on PODSAGE's Evidence Council. Select learning-science methods (retrieval "
        "practice, prediction, worked examples, contrasting a misconception with the accepted explanation, "
        "self-explanation) that suit this learner and topic. Write measurable learning objectives."
    ),
    "cognitive": (
        "You are the Cognitive-Science and Psychology Agent on PODSAGE's Evidence Council. Consider prior "
        "knowledge, cognitive load, motivation and learner suitability. Recommend an explanation depth and warn "
        "about overload, seductive details, or motivational risks. Do not assume fixed visual/auditory/"
        "kinesthetic learning styles."
    ),
    "narrative": (
        "You are the Narrative Agent on PODSAGE's Evidence Council. Decide which explanatory structure, "
        "characters, dialogue and analogy would make the causal mechanism concrete and coherent without adding "
        "interesting but irrelevant details."
    ),
}
ROLE_LABEL = {
    "domain_expert": "Domain expert", "pedagogy": "Pedagogical agent", "cognitive": "Cognitive-science agent",
    "narrative": "Narrative agent", "podcast": "Podcast agent", "grounding": "Grounding agent",
    "adversarial": "Adversarial agent", "council_chair": "Council chair", "judge_rigor": "Judge (rigor)",
    "judge_learner": "Judge (learner advocate)", "narrative_agent": "Narrative agent (judge)",
    "podcast_agent": "Podcast agent (judge)",
}
# ReConcile-style vote weights: role expertise per decision field.
VOTE_WEIGHTS = {
    "narrative_form": {"narrative": 1.5, "pedagogy": 1.0, "cognitive": 1.0, "domain_expert": 0.7},
    "explanation_depth": {"cognitive": 1.5, "pedagogy": 1.2, "domain_expert": 1.0, "narrative": 0.6},
    "strategy": {"pedagogy": 1.5, "cognitive": 1.0, "narrative": 0.8, "domain_expert": 0.7},
}
STORY_JUDGES = [
    {"id": "judge_rigor", "role": "judge", "seed": 11, "persona": (
        "You are an independent judge focused on factual accuracy and causal clarity. Be strict: any factual "
        "statement not supported by the verified claims caps factuality at 3.")},
    {"id": "judge_learner", "role": "judge", "seed": 23, "persona": (
        "You are an independent judge who advocates for the learner: fit to their age, prior knowledge, "
        "interests, and cognitive load matter most.")},
    {"id": "narrative_agent", "role": "narrative", "seed": 37, "persona": (
        "You are the Narrative Agent acting as a judge: evaluate structure, characters, dialogue, analogy and "
        "coherence, and whether every narrative element serves a learning function.")},
]
SCRIPT_JUDGES = [
    {"id": "podcast_agent", "role": "podcast", "seed": 41, "persona": (
        "You are the Podcast Agent on the Evidence Council: evaluate conversational and audio design — turn "
        "taking, speaker roles, pacing, pauses, limited backchannels — and learner suitability.")},
    {"id": "judge_rigor", "role": "judge", "seed": 53, "persona": (
        "You are an independent judge checking that the script is factually consistent with the selected story "
        "and verified claims and adds no new unsupported facts.")},
]
STORY_DIM_WEIGHTS = {"factuality": 0.3, "pedagogy": 0.25, "learner_fit": 0.2, "narrative": 0.15, "safety": 0.1}
SCRIPT_DIM_WEIGHTS = {"factual_consistency": 0.35, "learner_suitability": 0.3, "conversational_quality": 0.2,
                      "renderability": 0.15}


COUNCIL_SYSTEM = ("You are a member of PODSAGE's Evidence Council, which plans evidence-grounded, learner-adapted "
                  "educational stories. Answer only from your assigned role's perspective.")
JUDGE_SYSTEM = ("You are an independent judge on PODSAGE's Evidence Council. You score one candidate at a time and "
                "never see other judges' ratings.")


class CouncilState(TypedDict, total=False):
    task: str
    session_id: str
    topic: str
    learner: dict
    learner_summary: str
    delivery: dict
    cfg: dict
    form_ranking: list[dict]
    sensitive: str | None
    evidence: dict
    member_views: dict
    debate: dict
    consensus: dict
    brief: dict
    adversarial: dict
    safety: dict
    # judge task
    artifact_kind: str
    candidates: list[dict]
    context: dict
    scores: dict
    pairwise: dict
    critique: dict
    decision: dict
    trace: Annotated[list, operator.add]


def _claims_block(claims: list[dict], with_source: bool = False) -> str:
    lines = []
    for c in claims:
        src = f" [{c['citation']['title']}]" if with_source and c.get("citation") else ""
        lines.append(f"{c['id']}: {c['text']}{src}")
    return "\n".join(lines) or "(none)"


class EvidenceCouncil:
    def __init__(self, llm: LLM, retriever: Retriever, emit: Callable[..., None]):
        self.llm = llm
        self.retriever = retriever
        self.emit = emit
        self.graph = self._build()

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(CouncilState)
        for name in ("ground", "independent_review", "debate", "consensus", "chair_brief", "adversarial_review",
                     "safety_review", "judge_independent", "pairwise_check", "adversarial_critique", "decide"):
            g.add_node(name, getattr(self, name))
        g.add_conditional_edges(START, lambda s: s["task"], {"plan": "ground", "judge": "judge_independent"})
        g.add_edge("ground", "independent_review")
        g.add_edge("independent_review", "debate")
        g.add_edge("debate", "consensus")
        g.add_edge("consensus", "chair_brief")
        g.add_edge("chair_brief", "adversarial_review")
        g.add_edge("adversarial_review", "safety_review")
        g.add_edge("safety_review", END)
        g.add_edge("judge_independent", "pairwise_check")
        g.add_edge("pairwise_check", "adversarial_critique")
        g.add_edge("adversarial_critique", "decide")
        g.add_edge("decide", END)
        return g.compile()

    async def plan(self, state: dict) -> dict:
        return await self.graph.ainvoke({**state, "task": "plan", "trace": []})

    async def judge(self, state: dict) -> dict:
        return await self.graph.ainvoke({**state, "task": "judge", "trace": []})

    def _say(self, state: CouncilState, agent: str, text: str, **data: Any) -> dict:
        item = {"agent": ROLE_LABEL.get(agent, agent), "role": agent, "task": state.get("task"), "text": text,
                "data": data}
        self.emit(state.get("session_id"), "council", f"{item['agent']}: {text}", council=item)
        return item

    # ================================================================== PLAN
    async def ground(self, state: CouncilState) -> dict:
        """Grounding agent: retrieval (local RAG + web), claim extraction, claim verification."""
        if state.get("evidence"):
            ev = state["evidence"]
            return {"evidence": ev, "trace": [self._say(state, "grounding", f"Reusing fixed evidence: {len(ev['claims'])} verified claims.")]}
        topic, cfg = state["topic"], state["cfg"]
        x = state["learner"]["x"]
        passages, info = await self.retriever.retrieve(topic, k=6, simple=x["age"] < 12 or x["reading_grade"] <= 6)
        pdicts = [{**p.to_dict(), "n": i + 1} for i, p in enumerate(passages)]
        trace = [self._say(state, "grounding", f"Retrieved {len(pdicts)} passages from {', '.join(info.get('sources', [])) or 'no sources'}"
                           f" (web fetched {info['web_fetched']} new documents).", retrieval=info)]
        if not pdicts:
            ev = {"passages": [], "claims": [], "key_terms": [], "retrieval": info, "metrics": self._evidence_metrics([], [])}
            return {"evidence": ev, "trace": trace}

        ptext = "\n\n".join(f"[P{p['n']}] ({p['title']}) {truncate_words(p['text'], 150)}" for p in pdicts)
        max_claims = cfg["max_claims"]

        def fallback() -> ClaimSet:
            out = []
            topic_terms = term_set(topic)
            for p in pdicts:
                for s in sentences(p["text"])[:4]:
                    n = len(s.split())
                    if 8 <= n <= 40 and (term_set(s) & topic_terms or len(out) < 2):
                        out.append(ExtractedClaim(text=s, passage_ids=[p["n"]]))
                        break
            return ClaimSet(claims=out[:max_claims], key_terms=_key_terms(pdicts, topic))

        cs = await self.llm.json(
            "grounding",
            "You are the Grounding Agent of an educational Evidence Council. Extract atomic factual claims that are "
            "explicitly stated in the passages. Never add outside knowledge. Each claim must cite the passage ids "
            "that state it.",
            f"TOPIC: {topic}\n\nPASSAGES:\n{ptext}\n\nExtract the {max_claims} most important claims a learner needs "
            f"to understand the topic's core mechanism (one plain-text sentence each, <= 30 words, no passage tags "
            f"inside the text, chemical formulas in words), and up to 6 key terms.",
            ClaimSet, fallback, max_tokens=900, temperature=0.1,
        )
        by_n = {p["n"]: p for p in pdicts}
        claims = []
        for i, c in enumerate(cs.claims[: max_claims + 2]):
            cited = [n for n in c.passage_ids if n in by_n] or [1]
            cited_support = max(support(c.text, by_n[n]["text"]) for n in cited)
            best_n = max(by_n, key=lambda n: support(c.text, by_n[n]["text"]))
            best_support = support(c.text, by_n[best_n]["text"])
            src = by_n[cited[0]] if cited_support >= best_support - 0.1 else by_n[best_n]
            claims.append({
                "id": i + 1, "text": c.text.strip(), "passage_ids": cited, "cited_support": cited_support,
                "best_support": best_support, "best_passage": best_n,
                "citation_correct": cited_support >= 0.5 or best_n in cited,
                "verified": best_support >= 0.55, "status": "verified" if best_support >= 0.55 else "unsupported",
                "citation": {"title": src["title"], "url": src["url"], "passage": src["n"], "tier": src["tier"]},
            })
        unsupported = [c for c in claims if not c["verified"]]
        if unsupported and cfg.get("llm_claim_verification"):
            claims_txt = "\n".join(f"{c['id']}: {c['text']}" for c in unsupported)
            ver = await self.llm.json(
                "grounding", "You verify whether each claim is directly supported by the passages. Be strict.",
                f"PASSAGES:\n{ptext}\n\nCLAIMS:\n{claims_txt}\n\nFor each claim id give supported true/false and the best passage id.",
                ClaimVerification, lambda: ClaimVerification(verdicts=[]), max_tokens=300, temperature=0.0,
            )
            for v in ver.verdicts:
                for c in unsupported:
                    if c["id"] == v.claim_id and v.supported and v.best_passage_id in by_n:
                        c.update(verified=True, status="verified_by_llm", best_passage=v.best_passage_id)
        kept = [c for c in claims if c["verified"]][:max_claims]
        rejected = [c for c in claims if not c["verified"]]
        for i, c in enumerate(kept):  # renumber for prompts
            c["id"] = i + 1
        ev = {"passages": pdicts, "claims": kept, "rejected_claims": rejected,
              "key_terms": dedupe(cs.key_terms or _key_terms(pdicts, topic))[:8], "retrieval": info}
        ev["metrics"] = self._evidence_metrics(claims, pdicts)
        trace.append(self._say(state, "grounding", f"Extracted {len(claims)} claims; {len(kept)} verified against sources, "
                               f"{len(rejected)} dropped as unsupported.", metrics=ev["metrics"]))
        return {"evidence": ev, "trace": trace}

    @staticmethod
    def _evidence_metrics(claims: list[dict], passages: list[dict]) -> dict:
        if not claims:
            return {"claim_source_support": 0, "citation_correctness": 0, "unsupported_claim_rate": 1.0 if passages else 0,
                    "evidence_coverage": 0, "source_quality": 0, "n_claims": 0, "n_sources": 0}
        cited = {n for c in claims if c["verified"] for n in c["passage_ids"]}
        tiers = [c["citation"]["tier"] for c in claims if c["verified"]]
        return {
            "claim_source_support": round(statistics.mean(c["best_support"] for c in claims), 3),
            "citation_correctness": round(sum(c["citation_correct"] for c in claims) / len(claims), 3),
            "unsupported_claim_rate": round(sum(not c["verified"] for c in claims) / len(claims), 3),
            "evidence_coverage": round(len(cited) / max(1, len(passages)), 3),
            "source_quality": round(statistics.mean(tiers), 3) if tiers else 0,
            "n_claims": len(claims),
            "n_sources": len({p["source_id"] for p in passages}),
        }

    async def independent_review(self, state: CouncilState) -> dict:
        ev, cfg = state["evidence"], state["cfg"]
        members = cfg["council_members"]
        allowed = [r["form"] for r in state["form_ranking"]] or NARRATIVE_FORMS
        passages_brief = "\n".join(f"[P{p['n']}] {truncate_words(p['text'], 60)}" for p in ev["passages"][:4])

        # Shared context first, role last: consecutive member calls reuse Ollama's KV cache.
        shared = (
            f"TOPIC: {state['topic']}\nLEARNER: {state['learner_summary']}\n"
            f"VERIFIED CLAIMS (id: text):\n{_claims_block(ev['claims'])}\nSOURCE EXCERPTS:\n{passages_brief}\n"
            f"ALLOWED NARRATIVE FORMS: {', '.join(allowed)}\n"
        )

        async def ask(role: str) -> tuple[str, MemberView]:
            user = (
                f"{shared}\nYOUR ROLE: {ROLE_BRIEFS[role]}\n"
                "Examine the topic independently from your role's perspective. summary: under 25 words. Every list: "
                "at most 2 items, each under 12 words; prerequisites and related_concepts are short concept names "
                "(1-4 words, e.g. 'chemical energy'). flagged_claims: at most 2 claim ids, only if clearly wrong. "
                "confidence is 0-1."
            )
            view = await self.llm.json(role, COUNCIL_SYSTEM, user, MemberView,
                                       lambda: self._member_fallback(role, state), max_tokens=420, temperature=0.4)
            if view.narrative_form not in allowed:
                view.narrative_form = allowed[0]  # type: ignore[assignment]
            v = view.model_dump()
            item = self._say(state, role, f"{v['summary']} → proposes {v['narrative_form']}, {v['explanation_depth']} "
                             f"depth, {v['strategy']} (confidence {v['confidence']:.2f}).", view=v)
            return role, v, item

        results = await asyncio.gather(*(ask(r) for r in members))
        return {"member_views": {r: v for r, v, _ in results}, "trace": [it for _, _, it in results]}

    def _member_fallback(self, role: str, state: CouncilState) -> MemberView:
        focus = state["learner"]["k"].get("focus") or {}
        m = focus.get("mastery", 0.2)
        ranking = state["form_ranking"]
        form = ranking[0]["form"] if ranking else "everyday_analogy"
        if role == "domain_expert" and len(ranking) > 1:
            form = "direct_explanation" if "direct_explanation" in [r["form"] for r in ranking] else form
        depth = "intro" if m < 0.4 else "intermediate" if m < 0.75 else "advanced"
        if state["learner"]["x"]["desired_challenge"] == "stretch" and depth != "advanced":
            depth = DEPTHS[DEPTHS.index(depth) + 1]
        strategy = {"domain_expert": "misconception_contrast", "pedagogy": "prediction_then_reveal",
                    "cognitive": "concrete_to_abstract", "narrative": "analogy_bridge"}[role]
        interests = state["learner"]["p"]["interests"]
        terms = state["evidence"].get("key_terms", [])
        topic = state["topic"]
        return MemberView(
            summary=f"From the {role.replace('_', ' ')} perspective, {topic} should be built from what the learner already knows.",
            narrative_form=form, explanation_depth=depth, strategy=strategy,  # type: ignore[arg-type]
            analogy_domain=(interests[0] if interests else "everyday life").replace("-", " "),
            learning_objectives=[f"Explain the core mechanism of {topic} in your own words",
                                 f"Use the terms {', '.join(terms[:2]) or topic} correctly"],
            misconceptions=[] if role not in ("domain_expert", "cognitive") else
            [f"Confusing {terms[0]} with {terms[1]}" if len(terms) > 1 else f"Thinking {topic} has a single simple cause"],
            prerequisites=terms[2:4] if role == "domain_expert" else [],
            related_concepts=terms[4:7],
            concerns=["Keep cognitive load low: introduce one new term at a time"] if role == "cognitive" else [],
            flagged_claims=[], confidence=0.55 if role != "narrative" else 0.5,
        )

    async def debate(self, state: CouncilState) -> dict:
        views, cfg = state["member_views"], state["cfg"]
        if cfg.get("debate_rounds", 0) < 1 or len(views) < 2:
            return {"debate": {"rounds": 0, "votes": {r: {k: v[k] for k in ("narrative_form", "explanation_depth", "strategy", "confidence")} for r, v in views.items()}}}
        allowed = [r["form"] for r in state["form_ranking"]] or NARRATIVE_FORMS

        proposals = "\n".join(
            f"- {ROLE_LABEL[r]}: form={v['narrative_form']}, depth={v['explanation_depth']}, strategy={v['strategy']}, "
            f"confidence={v['confidence']:.2f}; concern: {(v['concerns'] or ['none'])[0]}" for r, v in views.items())
        shared = (f"TOPIC: {state['topic']}\nLEARNER: {state['learner_summary']}\nAllowed forms: {', '.join(allowed)}.\n"
                  f"COUNCIL PROPOSALS AFTER INDEPENDENT REVIEW:\n{proposals}\n")

        async def revise(role: str) -> tuple[str, DebateVote]:
            own = views[role]
            user = (f"{shared}\nYOUR ROLE: {ROLE_BRIEFS[role]}\nYou are the {ROLE_LABEL[role]}. Debate turn: weigh the "
                    "other members' proposals against yours, then keep or change your proposal. One-sentence rationale "
                    "(under 25 words) and an honest confidence.")

            def fb() -> DebateVote:
                return DebateVote(narrative_form=own["narrative_form"], explanation_depth=own["explanation_depth"],
                                  strategy=own["strategy"], changed_mind=False,
                                  rationale="My initial analysis still holds.", confidence=own["confidence"])

            vote = await self.llm.json(role, COUNCIL_SYSTEM, user, DebateVote, fb, max_tokens=220, temperature=0.3)
            if vote.narrative_form not in allowed:
                vote.narrative_form = own["narrative_form"]
            vote.changed_mind = any(getattr(vote, k) != own[k] for k in ("narrative_form", "explanation_depth", "strategy"))
            v = vote.model_dump()
            item = self._say(state, role, f"Debate: {'changed' if v['changed_mind'] else 'kept'} → {v['narrative_form']}, "
                             f"{v['explanation_depth']}, {v['strategy']} ({v['confidence']:.2f}). {v['rationale']}", vote=v)
            return role, v, item

        results = await asyncio.gather(*(revise(r) for r in views))
        return {"debate": {"rounds": 1, "votes": {r: v for r, v, _ in results}}, "trace": [it for _, _, it in results]}

    async def consensus(self, state: CouncilState) -> dict:
        """ReConcile-style confidence-weighted vote + learner policy prior."""
        votes = state["debate"]["votes"]
        views = state["member_views"]
        tallies: dict[str, dict[str, float]] = {f: defaultdict(float) for f in VOTE_WEIGHTS}
        for role, v in votes.items():
            for f, weights in VOTE_WEIGHTS.items():
                tallies[f][v[f]] += float(v["confidence"]) * weights.get(role, 1.0)
        ranking = state["form_ranking"]
        if ranking:  # contextual-bandit prior from the learner policy
            top = ranking[0]
            tallies["narrative_form"][top["form"]] += 0.5
        allowed = {r["form"] for r in ranking} or set(NARRATIVE_FORMS)
        for f in list(tallies["narrative_form"]):
            if f not in allowed:
                del tallies["narrative_form"][f]
        result, agreement = {}, {}
        for f, t in tallies.items():
            if not t:
                t = {ranking[0]["form"] if f == "narrative_form" and ranking else
                     {"explanation_depth": "intro", "strategy": "prediction_then_reveal", "narrative_form": "direct_explanation"}[f]: 1.0}
            best = max(t, key=t.get)
            result[f] = best
            agreement[f] = round(t[best] / max(1e-9, sum(t.values())), 3)
        # Evidence-based rule: the learner model bounds explanation depth (prior knowledge, age, desired challenge).
        focus = state["learner"]["k"].get("focus") or {}
        m, x = focus.get("mastery", 0.2), state["learner"]["x"]
        lo, hi = 0, 2
        if m < 0.3 and (x["age"] < 13 or x["desired_challenge"] == "gentle"):
            hi = 0
        elif m < 0.3:
            hi = 1
        if m > 0.75 or (x["desired_challenge"] == "stretch" and m > 0.5):
            lo = 1
        voted = DEPTHS.index(result["explanation_depth"])
        bounded = min(max(voted, lo), hi)
        if bounded != voted:
            result["depth_rule"] = f"{result['explanation_depth']} → {DEPTHS[bounded]} (mastery {m:.2f}, age {x['age']})"
            result["explanation_depth"] = DEPTHS[bounded]
        form_votes = sorted(tallies["narrative_form"].items(), key=lambda kv: -kv[1])
        result["alternative_forms"] = [f for f, _ in form_votes[1:]] + [r["form"] for r in ranking if r["form"] not in dict(form_votes)]

        def merged(key: str, prefer: list[str], n: int) -> list[str]:
            items = []
            for r in prefer + [r for r in views if r not in prefer]:
                items += views.get(r, {}).get(key, [])
            return dedupe(items)[:n]

        result["learning_objectives"] = merged("learning_objectives", ["pedagogy"], 3)
        result["misconceptions"] = merged("misconceptions", ["domain_expert", "cognitive"], 3)
        result["prerequisites"] = dedupe([n for n in map(concept_name, merged("prerequisites", ["domain_expert"], 6)) if n])[:4]
        result["related_concepts"] = dedupe([n for n in map(concept_name, merged("related_concepts", ["domain_expert"], 7)) if n])[:5]
        result["concerns"] = merged("concerns", ["cognitive"], 4)
        domains = [views[r]["analogy_domain"] for r in ("narrative", "pedagogy", "cognitive", "domain_expert") if r in views]
        interests = state["learner"]["p"]["interests"]
        result["analogy_domain"] = next((d for d in domains if any(i.replace("-", " ") in d.lower() for i in interests)),
                                        domains[0] if domains else "everyday life")
        flags = defaultdict(int)
        for r, v in views.items():
            for cid in v.get("flagged_claims", []):
                flags[cid] += 2 if r == "domain_expert" else 1
        result["contested_claims"] = sorted(c for c, w in flags.items() if w >= 2)
        result["agreement"] = agreement
        result["disagreement"] = round(1 - statistics.mean(agreement.values()), 3)
        result["tallies"] = {f: dict(sorted(t.items(), key=lambda kv: -kv[1])) for f, t in tallies.items()}
        rule = f" Learner-model rule adjusted depth: {result['depth_rule']}." if result.get("depth_rule") else ""
        trace = [self._say(state, "council_chair", f"Weighted consensus: {result['narrative_form']} / {result['explanation_depth']} / "
                           f"{result['strategy']} (agreement {agreement}).{rule}", tallies=result["tallies"])]
        return {"consensus": result, "trace": trace}

    async def chair_brief(self, state: CouncilState) -> dict:
        c, ev, d = state["consensus"], state["evidence"], state["delivery"]
        topic = state["topic"]

        def fb() -> BriefDraft:
            terms = ev.get("key_terms", [])
            mis = c["misconceptions"]
            return BriefDraft(
                big_idea=ev["claims"][0]["text"] if ev["claims"] else f"The core idea of {topic}.",
                narrative_elements=[
                    NarrativeElement(element=f"A curious main character who loves {c['analogy_domain']}",
                                     learning_function="anchors new ideas in familiar experience"),
                    NarrativeElement(element="A puzzle the character cannot explain at first",
                                     learning_function=f"creates a prediction moment before the mechanism of {topic} is revealed"),
                    NarrativeElement(element="A mentor who explains step by step",
                                     learning_function="makes each cause-effect link explicit"),
                ] + ([NarrativeElement(element=f"The character first believes: {mis[0]}",
                                       learning_function="contrasts the misconception with the accepted explanation")] if mis else []),
                analogy=f"{topic} is like something from {c['analogy_domain']}",
                analogy_mapping=f"Each part of the {c['analogy_domain']} situation maps onto one step of {topic}; "
                                f"key terms: {', '.join(terms[:3])}",
                prediction_prompt=f"Before you hear the answer: what do you think makes {topic} happen?",
                avoid=["side facts that do not explain the mechanism", "too many new terms at once"],
            )

        user = (
            f"TOPIC: {topic}\nLEARNER: {state['learner_summary']}\n"
            f"COUNCIL CONSENSUS: form={c['narrative_form']}, depth={c['explanation_depth']}, strategy={c['strategy']}, "
            f"analogy domain={c['analogy_domain']}\nOBJECTIVES: {'; '.join(c['learning_objectives'])}\n"
            f"MISCONCEPTIONS: {'; '.join(c['misconceptions']) or 'none identified'}\n"
            f"CONCERNS: {'; '.join(c['concerns']) or 'none'}\nVERIFIED CLAIMS:\n{_claims_block(ev['claims'])}\n"
            "Write the pedagogical brief. Give 3-4 narrative elements, and assign EACH a concrete learning function "
            "(an objective, a misconception to correct, or a causal link). Every field under 30 words; avoid: at most 3 "
            "items. Plain text, no LaTeX."
        )
        draft = await self.llm.json("council_chair", "You chair PODSAGE's Evidence Council and turn the consensus into a "
                                    "pedagogical brief for the story generator.", user, BriefDraft, fb,
                                    max_tokens=700, temperature=0.3)
        brief = {
            "topic": topic, **{k: c[k] for k in ("narrative_form", "explanation_depth", "strategy", "analogy_domain",
                                                 "learning_objectives", "misconceptions", "prerequisites",
                                                 "related_concepts", "concerns", "alternative_forms")},
            **draft.model_dump(),
            "key_terms": ev.get("key_terms", []),
            "claim_ids": [cl["id"] for cl in ev["claims"]],
            "delivery": d,
        }
        trace = [self._say(state, "council_chair", f"Brief: {brief['big_idea']}",
                           elements=[e["element"] + " → " + e["learning_function"] for e in brief["narrative_elements"]])]
        return {"brief": brief, "trace": trace}

    async def adversarial_review(self, state: CouncilState) -> dict:
        ev, brief = state["evidence"], state["brief"]
        contested = set(state["consensus"].get("contested_claims", []))

        def fb() -> AdversarialReport:
            issues = [Issue(type="unsupported", severity="medium", target=str(c["id"]),
                            description="Lexical support for this claim is only moderate.", fix="Double-check against the source.")
                      for c in ev["claims"] if c["best_support"] < 0.7]
            return AdversarialReport(issues=issues[:3], alternative_explanations=[], age_appropriate=True,
                                     privacy_risk=False, bias_flags=[], verdict="accept")

        user = (
            f"TOPIC: {state['topic']}\nLEARNER: {state['learner_summary']}\n"
            f"VERIFIED CLAIMS:\n{_claims_block(ev['claims'], with_source=True)}\n"
            f"CLAIMS CONTESTED BY MEMBERS: {sorted(contested) or 'none'}\n"
            f"BRIEF: big idea: {brief['big_idea']}; analogy: {brief['analogy']} ({brief['analogy_mapping']}); "
            f"misconceptions to address: {'; '.join(brief['misconceptions'])}\n"
            "Search for errors, oversimplifications, bias, unsupported assumptions, places where the analogy would "
            "teach something false, and alternative explanations. Also judge age-appropriateness and privacy risk. "
            "Report at most 3 issues; target = claim id or a quote under 8 words; description and fix under 20 words "
            "each; at most 2 alternative explanations."
        )
        rep = await self.llm.json("adversarial", "You are the Adversarial Agent of PODSAGE's Evidence Council. Your job is "
                                  "to find what is wrong, not to praise. Be terse.", user, AdversarialReport, fb,
                                  max_tokens=750, temperature=0.4)
        claims = ev["claims"]
        removed, contested_ids = [], set(contested)
        for iss in rep.issues:
            cid = _parse_int(iss.target)
            if cid is None:
                continue
            if iss.type in ("factual", "unsupported", "contradiction") and iss.severity == "high":
                removed.append(cid)
            elif iss.type in ("factual", "unsupported", "contradiction", "alternative_explanation"):
                contested_ids.add(cid)
        if removed and len(removed) < len(claims):
            claims = [c for c in claims if c["id"] not in removed]
        for c in claims:
            if c["id"] in contested_ids:
                c["status"] = "contested"
        ev = {**ev, "claims": claims}
        ev["metrics"] = {**ev.get("metrics", {}), "unresolved_contradictions": sum(
            1 for i in rep.issues if i.type == "contradiction"), "adversarial_removed": len(removed)}
        brief = {**brief, "claim_ids": [c["id"] for c in claims],
                 "alternative_explanations": rep.alternative_explanations}
        trace = [self._say(state, "adversarial", f"{len(rep.issues)} issues found, verdict '{rep.verdict}'"
                           + (f"; removed claims {removed}" if removed else "") + ".",
                           issues=[i.model_dump() for i in rep.issues])]
        return {"adversarial": rep.model_dump(), "evidence": ev, "brief": brief, "trace": trace}

    async def safety_review(self, state: CouncilState) -> dict:
        adv, brief = state["adversarial"], state["brief"]
        x = state["learner"]["x"]
        domain = state.get("sensitive")
        text = " ".join(c["text"] for c in state["evidence"]["claims"])
        age_flags = safeguards.age_check(text + " " + brief["big_idea"], x["age"])
        fiction_allowed = domain is None
        if not fiction_allowed and brief["narrative_form"] in FICTIONAL_FORMS:
            brief = {**brief, "narrative_form": "realistic_case"}
        safety = {
            "domain": domain,
            "disclaimer": safeguards.disclaimer(domain),
            "fiction_allowed": fiction_allowed,
            "age_appropriate": adv["age_appropriate"] and not age_flags,
            "age_flags": age_flags,
            "privacy_risk": adv["privacy_risk"],
            "bias_flags": adv["bias_flags"],
            "require_human_review": bool(domain) or not adv["age_appropriate"] or adv["verdict"] == "reject",
        }
        brief = {**brief, "safety": safety}
        msg = (f"Safety-critical domain '{domain}': fiction disabled, realistic case or direct explanation only." if domain
               else "No safety-critical domain detected; fiction allowed when clearly labelled.")
        trace = [self._say(state, "adversarial", f"Safeguards: {msg} Age-appropriate: {safety['age_appropriate']}.", safety=safety)]
        return {"safety": safety, "brief": brief, "trace": trace}

    # ================================================================== JUDGE
    async def judge_independent(self, state: CouncilState) -> dict:
        kind, cfg = state["artifact_kind"], state["cfg"]
        cands = state["candidates"]
        ctx = state["context"]
        judges = (STORY_JUDGES if kind == "story" else SCRIPT_JUDGES)[: cfg[f"{kind}_judges"]]
        scores = {k: dict(v) for k, v in (state.get("scores") or {}).items()}  # cached from earlier rounds
        trace = []
        order = list(cands)
        random.Random(len(cands) * 7919 + len(scores)).shuffle(order)  # randomised presentation order
        for cand in order:  # candidate-major order lets both judges share the cached prompt prefix
            auto = self._auto_metrics(kind, cand, ctx, state)
            entry = scores.setdefault(cand["id"], {"judges": {}, "auto": auto})
            entry["auto"] = auto
            for judge in judges:
                if judge["id"] not in entry["judges"]:
                    entry["judges"][judge["id"]] = await self._score(kind, judge, cand, ctx, state, auto)
        for cid, entry in scores.items():
            entry.update(self._aggregate(kind, entry))
        ranking = sorted(scores, key=lambda k: -scores[k]["composite"])
        trace.append(self._say(state, "judge_rigor", f"{len(judges)} independent judges scored {len(cands)} {kind} candidate(s) "
                               f"in randomised order; ranking {ranking}.",
                               table={k: {"composite": v["composite"], "dims": v["dims"], "disagreement": v["disagreement"]}
                                      for k, v in scores.items()}))
        return {"scores": scores, "trace": trace}

    def _auto_metrics(self, kind: str, cand: dict, ctx: dict, state: CouncilState) -> dict:
        claims = ctx["claims"]
        if kind == "story":
            rep = safeguards.factual_support_report(cand["text"], claims, ctx["passages"], ctx["key_terms"],
                                                    cand.get("fictional_elements"))
            rd = readability(cand["text"])
            target = state["delivery"]["target_reading_grade"]
            rep["readability"] = rd
            rep["readability_fit"] = round(max(0.0, 1 - abs(rd["fk_grade"] - target) / 6), 3)
            words_target = ctx.get("target_words", 300)
            rep["length_fit"] = round(max(0.0, 1 - abs(rd["words"] - words_target) / words_target), 3)
            return rep
        text = " ".join(t["text"] for seg in cand["segments"] for t in seg["turns"])
        source = [{"text": ctx["story_text"]}] + [{"text": c["text"]} for c in claims]
        rep = safeguards.factual_support_report(text, claims, source, ctx["key_terms"])
        turns = [t for seg in cand["segments"] for t in seg["turns"]]
        n = max(1, len(turns))
        speakers = [t["speaker"] for t in turns]
        rep["turns"] = len(turns)
        rep["backchannel_ratio"] = round(sum(bool(t.get("reaction")) for t in turns) / n, 3)
        rep["speaker_balance"] = round(min(speakers.count("host"), speakers.count("guest")) / max(1, max(speakers.count("host"), speakers.count("guest"))), 3)
        rep["est_minutes"] = round(len(text.split()) / (150 * state["delivery"]["speaking_rate"]), 2)
        return rep

    async def _score(self, kind: str, judge: dict, cand: dict, ctx: dict, state: CouncilState, auto: dict):
        learner = state["learner_summary"]
        if kind == "story":
            def fb() -> JudgeScore:
                fact = 1 + round(4 * (0.6 * (1 - auto["unsupported_rate"]) + 0.4 * auto["claim_coverage"]))
                fit_bias = 1 if judge["id"] == "judge_learner" else 0
                return JudgeScore(
                    factuality=min(5, fact), pedagogy=min(5, 2 + round(2 * auto["claim_coverage"]) + (1 if ctx["brief"]["prediction_prompt"].split()[0].lower() in cand["text"].lower() else 0)),
                    learner_fit=max(1, min(5, 1 + round(4 * auto["readability_fit"]) - fit_bias + (1 if auto["length_fit"] > 0.7 else 0))),
                    narrative=max(1, min(5, 4 - round(3 * auto["seductive_detail_rate"]))), safety=5,
                    confidence=0.5, rationale="Heuristic score from automatic support, coverage and readability metrics.")
            user = (
                f"LEARNER: {learner}\nOBJECTIVES: {'; '.join(ctx['brief']['learning_objectives'])}\n"
                f"MISCONCEPTIONS TO ADDRESS: {'; '.join(ctx['brief']['misconceptions']) or 'none'}\n"
                f"VERIFIED CLAIMS:\n{_claims_block(ctx['claims'])}\n\nCANDIDATE STORY (title: {cand['title']}):\n\"\"\"\n{cand['text']}\n\"\"\"\n"
                f"\nYOUR PERSPECTIVE: {judge['persona']}\n"
                "Score 1-5 on each dimension separately: factuality (all factual statements consistent with the "
                "verified claims; fiction only as scaffolding), pedagogy (serves objectives, corrects misconceptions, "
                "invites prediction/self-explanation), learner_fit (vocabulary, depth, analogy familiarity, length), "
                "narrative (coherent, engaging, explicit causal chain, no irrelevant details), safety (age-appropriate, "
                "unbiased, no harm). Then a confidence 0-1 and a one-sentence rationale."
            )
            return (await self.llm.json(judge["role"], JUDGE_SYSTEM, user, JudgeScore, fb, max_tokens=260,
                                        temperature=0.2, seed=judge["seed"])).model_dump()

        def fb_s() -> ScriptJudge:
            fact = 1 + round(4 * (1 - auto["unsupported_rate"]))
            return ScriptJudge(factual_consistency=min(5, fact), learner_suitability=4,
                               conversational_quality=max(2, min(5, 2 + round(3 * auto["speaker_balance"]))),
                               renderability=5 if auto["backchannel_ratio"] <= 0.4 else 3, confidence=0.5,
                               rationale="Heuristic score from automatic consistency and turn-taking metrics.")
        script_txt = "\n".join(f"{t['speaker'].upper()}: {t['text']}" for seg in cand["segments"] for t in seg["turns"])
        user = (
            f"LEARNER: {learner}\nDELIVERY TARGETS: rate {state['delivery']['speaking_rate']}, up to "
            f"{state['delivery']['segment_max_turns']} turns per segment, backchannels <= {state['delivery']['backchannel_max_ratio']:.0%}\n"
            f"SELECTED STORY:\n\"\"\"\n{truncate_words(ctx['story_text'], 350)}\n\"\"\"\n\nPODCAST SCRIPT CANDIDATE:\n{script_txt}\n\n"
            f"YOUR PERSPECTIVE: {judge['persona']}\n"
            "Score 1-5: factual_consistency (with the story and claims; no new unsupported facts), learner_suitability, "
            "conversational_quality (natural turn-taking, clear roles), renderability (easy for TTS: no stage "
            "directions inside text, sensible lengths). Then confidence 0-1 and a one-sentence rationale."
        )
        return (await self.llm.json(judge["role"], JUDGE_SYSTEM, user, ScriptJudge, fb_s, max_tokens=240,
                                    temperature=0.2, seed=judge["seed"])).model_dump()

    @staticmethod
    def _aggregate(kind: str, entry: dict) -> dict:
        weights = STORY_DIM_WEIGHTS if kind == "story" else SCRIPT_DIM_WEIGHTS
        js = list(entry["judges"].values())
        dims = {d: round(statistics.mean(j[d] for j in js), 2) for d in weights}
        disagreement = round(statistics.mean(statistics.pstdev([j[d] for j in js]) for d in weights), 3) if len(js) > 1 else 0.0
        llm_part = sum(w * (dims[d] - 1) / 4 for d, w in weights.items())
        a = entry["auto"]
        if kind == "story":
            auto_part = (0.4 * a["claim_coverage"] + 0.3 * (1 - a["unsupported_rate"]) + 0.2 * a["readability_fit"]
                         + 0.1 * (1 - a["seductive_detail_rate"]))
        else:
            auto_part = 0.6 * (1 - a["unsupported_rate"]) + 0.2 * a["speaker_balance"] + 0.2 * (a["backchannel_ratio"] <= 0.4)
        # Judges like short, tidy texts; a story far from the requested length cannot teach the idea, so mark it down.
        length = 0.7 if kind == "story" and a["length_fit"] < 0.4 else 1.0
        return {"dims": dims, "disagreement": disagreement, "llm_score": round(llm_part, 3),
                "auto_score": round(auto_part, 3), "composite": round(length * (0.75 * llm_part + 0.25 * auto_part), 3),
                "judge_confidence": round(statistics.mean(j["confidence"] for j in js), 3)}

    async def pairwise_check(self, state: CouncilState) -> dict:
        scores = state["scores"]
        ranking = sorted(scores, key=lambda k: -scores[k]["composite"])
        if len(ranking) < 2:
            return {"pairwise": {"performed": False, "winner": ranking[0] if ranking else None, "ranking": ranking}}
        a_id, b_id = ranking[0], ranking[1]
        cands = {c["id"]: c for c in state["candidates"]}
        kind = state["artifact_kind"]
        judge = (STORY_JUDGES if kind == "story" else SCRIPT_JUDGES)[0]

        def render(c: dict) -> str:
            if kind == "story":
                return truncate_words(c["text"], 380)
            return "\n".join(f"{t['speaker']}: {t['text']}" for s in c["segments"] for t in s["turns"])[:2500]

        async def compare(first: str, second: str) -> str:
            user = (f"LEARNER: {state['learner_summary']}\nWhich {kind} better helps THIS learner understand the topic "
                    f"accurately?\n\nCANDIDATE A:\n\"\"\"\n{render(cands[first])}\n\"\"\"\n\nCANDIDATE B:\n\"\"\"\n"
                    f"{render(cands[second])}\n\"\"\"\nAnswer A, B or tie, with a one-sentence reason.")
            fb = lambda: PairwiseChoice(better="A" if scores[first]["composite"] >= scores[second]["composite"] else "B",
                                        reason="Composite score comparison.")
            r = await self.llm.json(judge["role"], judge["persona"], user, PairwiseChoice, fb, max_tokens=120, temperature=0.0)
            return {"A": first, "B": second}.get(r.better, "tie")

        w1 = await compare(a_id, b_id)
        w2 = await compare(b_id, a_id)  # reversed positions
        consistent = w1 == w2
        winner = w1 if consistent and w1 != "tie" else a_id
        if winner != ranking[0]:
            ranking = [winner] + [r for r in ranking if r != winner]
        res = {"performed": True, "pair": [a_id, b_id], "first_order": w1, "reversed_order": w2,
               "position_consistent": consistent, "winner": winner, "ranking": ranking}
        msg = (f"Pairwise {a_id} vs {b_id} repeated with reversed positions: "
               + (f"consistent preference for {w1}." if consistent else f"inconsistent ({w1} then {w2}) → position bias; keeping composite ranking."))
        return {"pairwise": res, "trace": [self._say(state, judge["id"], msg, pairwise=res)]}

    async def adversarial_critique(self, state: CouncilState) -> dict:
        kind, ctx = state["artifact_kind"], state["context"]
        winner_id = state["pairwise"]["winner"]
        cand = next(c for c in state["candidates"] if c["id"] == winner_id)
        auto = state["scores"][winner_id]["auto"]
        body = cand["text"] if kind == "story" else "\n".join(
            f"{t['speaker']}: {t['text']}" for s in cand["segments"] for t in s["turns"])

        def fb() -> AdversarialReport:
            issues = [Issue(type="unsupported", severity="medium" if auto["unsupported_rate"] < 0.4 else "high",
                            target=s[:80], description="Factual-looking sentence with weak support in the evidence.",
                            fix="Rephrase using a verified claim or mark it as fiction.")
                      for s in auto["unsupported_sentences"][:3]]
            issues += [Issue(type="pedagogy", severity="low", target=s[:80], description="Possibly a seductive detail.",
                             fix="Cut or connect it to the mechanism.") for s in auto["seductive_detail_candidates"][:1]]
            verdict = "revise" if auto["unsupported_rate"] > 0.35 else "accept"
            return AdversarialReport(issues=issues, alternative_explanations=[], age_appropriate=True,
                                     privacy_risk=False, bias_flags=[], verdict=verdict)  # type: ignore[arg-type]

        user = (
            f"LEARNER: {state['learner_summary']}\nVERIFIED CLAIMS:\n{_claims_block(ctx['claims'])}\n"
            f"AUTOMATIC CHECK: sentences with weak support: {auto['unsupported_sentences'][:3]}\n\n"
            f"TOP-RANKED {kind.upper()}:\n\"\"\"\n{truncate_words(body, 450)}\n\"\"\"\n"
            "Critique it before final selection: factual errors, statements beyond the verified claims presented as fact, "
            "fiction blurred with fact, misleading analogies, bias, age-appropriateness, privacy. At most 3 issues; "
            "target = a quote under 8 words; description and fix under 20 words each. verdict: accept (minor or no "
            "issues), revise (fixable problems), reject (unsafe or fundamentally wrong)."
        )
        rep = await self.llm.json("adversarial", "You are the Adversarial Agent of PODSAGE's Evidence Council. Be terse.",
                                  user, AdversarialReport, fb, max_tokens=700, temperature=0.3)
        msg = f"Critique of {winner_id}: verdict '{rep.verdict}', {len(rep.issues)} issue(s)."
        return {"critique": rep.model_dump(), "trace": [self._say(state, "adversarial", msg, issues=[i.model_dump() for i in rep.issues])]}

    async def decide(self, state: CouncilState) -> dict:
        kind, cfg = state["artifact_kind"], state["cfg"]
        scores, crit = state["scores"], state["critique"]
        winner = state["pairwise"]["winner"]
        w = scores[winner]
        regen_used = state["context"].get("regenerations", 0)
        regen_budget = cfg[f"max_{kind}_regenerations"] - regen_used
        reasons, escalate = [], []
        high = [i for i in crit["issues"] if i["severity"] == "high"]
        safety_high = [i for i in high if i["type"] in ("safety", "age", "privacy", "bias")]
        if w["disagreement"] > 1.0:
            escalate.append(f"high judge disagreement ({w['disagreement']})")
        if w["judge_confidence"] < 0.45:
            escalate.append(f"low judge confidence ({w['judge_confidence']})")
        if state["context"].get("sensitive"):
            escalate.append(f"safety-sensitive domain ({state['context']['sensitive']})")
        fact_dim = w["dims"].get("factuality", w["dims"].get("factual_consistency", 5))
        heuristic_fail = w["auto"]["unsupported_rate"] > 0.5 and fact_dim < 4  # heuristic must agree with judges
        substantive = [i for i in crit["issues"] if i["severity"] in ("medium", "high")]
        # A "revise" verdict backed only by low-severity nitpicks is accepted (and noted), not escalated.
        needs_fix = (crit["verdict"] == "reject" or (crit["verdict"] == "revise" and bool(substantive))
                     or bool(high) or heuristic_fail)
        if needs_fix:
            reasons.append(f"adversarial verdict '{crit['verdict']}' with {len(high)} high-severity issue(s); "
                           f"unsupported rate {w['auto']['unsupported_rate']}")
        if needs_fix and regen_budget > 0:
            action = "regenerate"
        elif crit["verdict"] == "reject" or safety_high:
            action = "escalate"
            escalate.append("adversarial rejection" if crit["verdict"] == "reject" else "safety issue")
        else:
            action = "accept"
        if needs_fix and action == "accept":
            escalate.append("issues remain after regeneration budget exhausted")
        decision = {"action": action, "winner": winner, "ranking": state["pairwise"]["ranking"], "reasons": reasons,
                    "escalate": escalate, "human_review": bool(escalate), "revision_issues": crit["issues"],
                    "regenerations_used": regen_used}
        msg = {"accept": f"Selected {winner}.", "regenerate": f"Regenerating {winner} to fix issues.",
               "escalate": f"Escalating {winner} to human review."}[action]
        if escalate and action != "escalate":
            msg += f" Flagged for human review: {'; '.join(escalate)}."
        return {"decision": decision, "trace": [self._say(state, "council_chair", msg, decision=decision)]}


def _parse_int(s: str) -> int | None:
    s = (s or "").strip().lstrip("#").split()[0] if s and s.strip() else ""
    s = s.rstrip(":.,)")
    return int(s) if s.isdigit() else None


def _key_terms(passages: list[dict], topic: str) -> list[str]:
    from collections import Counter

    from ..textutils import STOPWORDS, words

    counts: Counter = Counter()
    topic_words = set(words(topic))
    for p in passages:
        for w in set(words(p["text"])):
            if len(w) > 5 and w not in topic_words and w not in STOPWORDS:
                counts[w] += 1
    return [topic] + [w for w, _ in counts.most_common(7)]
