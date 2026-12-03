"""Central LLM Orchestrator.

A directed LangGraph state graph. It receives the learner's request, retrieves
the learner state, calls the Evidence Council (a reusable subgraph) for
planning and for every selection decision, routes the council's
recommendations to the generation modules, and records assessment and
interaction data.

  load_learner_state ─▶ council_plan ─▶ prequestions ─▶ generate_stories
        ─▶ council_select_story ─(regenerate)─▶ revise_story ─┐
                 │◀──────────────────────────────────────────┘
                 ▼
        post_assessment ─▶ render_podcast ─▶ council_select_script ─(regenerate)─▶ revise_script
                 ─▶ synthesize_audio ─▶ record ─▶ END
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import traceback
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .agents import safeguards
from .llm import track_stats
from .storage.db import new_id
from .textutils import slugify, support

if TYPE_CHECKING:
    from .runtime import Runtime

log = logging.getLogger("podsage.orchestrator")


def _merge(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class PipelineState(TypedDict, total=False):
    session_id: str
    learner_id: str
    topic: str
    goal: str
    mode: str
    profile: str
    cfg: dict
    render_audio: bool
    evidence_override: dict | None
    blocked: str | None
    snapshot: dict
    learner_summary: str
    delivery: dict
    form_ranking: list[dict]
    features: list[float]
    sensitive: str | None
    memories: list[str]
    evidence: dict
    council: dict
    brief: dict
    prequestions: list[dict]
    stories: list[dict]
    story_judging: dict
    story_regenerations: int
    selected_story: dict
    assessment: list[dict]
    scripts: list[dict]
    script_judging: dict
    script_regenerations: int
    selected_script: dict
    audio: dict
    recommendations: list[dict]
    review_ids: list[str]
    timings: Annotated[dict, _merge]


PUBLIC_ITEM_KEYS = ("id", "type", "stem", "options", "format", "concept", "concept_label")


def public_items(items: list[dict]) -> list[dict]:
    return [{k: it[k] for k in PUBLIC_ITEM_KEYS if k in it} for it in items or []]


class Orchestrator:
    def __init__(self, rt: "Runtime"):
        self.rt = rt
        self.graph = self._build()
        self.results: dict[str, dict] = {}

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(PipelineState)
        nodes = ["load_learner_state", "council_plan", "prequestions", "generate_stories", "council_select_story",
                 "revise_story", "post_assessment", "render_podcast", "council_select_script", "revise_script",
                 "synthesize_audio", "record"]
        for n in nodes:
            g.add_node(n, self._timed(n, getattr(self, n)))
        g.add_edge(START, "load_learner_state")
        g.add_conditional_edges("load_learner_state", lambda s: "stop" if s.get("blocked") else "go",
                                {"stop": "record", "go": "council_plan"})
        g.add_edge("council_plan", "prequestions")
        g.add_edge("prequestions", "generate_stories")
        g.add_edge("generate_stories", "council_select_story")
        g.add_conditional_edges("council_select_story",
                                lambda s: "revise" if s["story_judging"]["decision"]["action"] == "regenerate" else "next",
                                {"revise": "revise_story", "next": "post_assessment"})
        g.add_edge("revise_story", "council_select_story")
        g.add_edge("post_assessment", "render_podcast")
        g.add_edge("render_podcast", "council_select_script")
        g.add_conditional_edges("council_select_script",
                                lambda s: "revise" if s["script_judging"]["decision"]["action"] == "regenerate" else "next",
                                {"revise": "revise_script", "next": "synthesize_audio"})
        g.add_edge("revise_script", "council_select_script")
        g.add_edge("synthesize_audio", "record")
        g.add_edge("record", END)
        return g.compile()

    def _timed(self, name: str, fn):
        async def wrapper(state: PipelineState) -> dict:
            t0 = time.perf_counter()
            out = await fn(state) or {}
            dt = round(time.perf_counter() - t0, 2)
            key = name if name not in (state.get("timings") or {}) else f"{name}#{len(state['timings'])}"
            out["timings"] = {key: dt}
            self._update(state["session_id"], out)
            return out
        return wrapper

    def emit(self, state: PipelineState, stage: str, message: str, **data: Any) -> None:
        self.rt.bus.emit(state["session_id"], stage, message, **data)

    def _update(self, session_id: str, partial: dict) -> None:
        res = self.results.setdefault(session_id, {})
        for k, v in partial.items():
            if k == "timings":
                res.setdefault("timings", {}).update(v)
            else:
                res[k] = v

    # ------------------------------------------------------------------ API
    def start(self, learner_id: str, topic: str, goal: str = "", mode: str = "learn", profile: str | None = None,
              render_audio: bool = True, evidence_override: dict | None = None) -> str:
        profile = profile or ("review" if mode == "review" else self.rt.settings.profile)
        sid = new_id("s_")
        self.rt.db.create_session(sid, learner_id, topic, mode, profile)
        state: PipelineState = {
            "session_id": sid, "learner_id": learner_id, "topic": topic.strip(), "goal": goal, "mode": mode,
            "profile": profile, "cfg": self.rt.settings.profile_cfg(profile), "render_audio": render_audio,
            "evidence_override": evidence_override, "story_regenerations": 0, "script_regenerations": 0,
            "timings": {},
        }
        self.results[sid] = {"session_id": sid, "learner_id": learner_id, "topic": topic, "mode": mode,
                             "profile": profile, "status": "running", "created_at": time.time()}
        self.rt.tasks[sid] = asyncio.create_task(self._run(state))
        return sid

    async def run_blocking(self, **kw) -> dict:
        sid = self.start(**kw)
        await self.rt.tasks[sid]
        return self.results[sid]

    async def _run(self, state: PipelineState) -> None:
        sid = state["session_id"]
        stats = track_stats()
        t0 = time.perf_counter()
        self.emit(state, "start", f"Session started for '{state['topic']}' ({state['profile']} profile).")
        try:
            await self.graph.ainvoke(state, {"recursion_limit": 40})
            res = self.results[sid]
            res["status"] = "blocked" if res.get("blocked") else "complete"
            res["metrics"] = self._system_metrics(res, stats.summary(), time.perf_counter() - t0)
            self.rt.db.finish_session(sid, res["status"], res, res["metrics"])
            self.emit(state, "done", f"Done in {res['metrics']['latency_s']} s with {res['metrics']['llm_calls']} LLM calls.",
                      metrics=res["metrics"])
        except Exception as e:
            log.exception("session %s failed", sid)
            res = self.results[sid]
            res.update(status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-2000:])
            self.rt.db.finish_session(sid, "error", res, {"llm": stats.summary()})
            self.emit(state, "error", f"Pipeline error: {e}")

    def get(self, session_id: str) -> dict | None:
        if session_id in self.results:
            return self.results[session_id]
        row = self.rt.db.get_session(session_id)
        if row and row.get("result"):
            self.results[session_id] = row["result"]
            return row["result"]
        return None

    @staticmethod
    def _system_metrics(res: dict, llm: dict, latency: float) -> dict:
        sj = res.get("story_judging") or {}
        pj = res.get("script_judging") or {}
        winner = (sj.get("decision") or {}).get("winner")
        return {
            "latency_s": round(latency, 2),
            "stage_latency_s": res.get("timings", {}),
            **{k: llm[k] for k in ("llm_calls", "llm_seconds", "prompt_tokens", "output_tokens", "fallbacks", "retries")},
            "llm_by_role": llm["by_role"],
            "story_regenerations": res.get("story_regenerations", 0),
            "script_regenerations": res.get("script_regenerations", 0),
            "council_disagreement": (res.get("council") or {}).get("consensus", {}).get("disagreement"),
            "judge_disagreement": (sj.get("scores") or {}).get(winner, {}).get("disagreement") if winner else None,
            "pairwise_position_consistent": (sj.get("pairwise") or {}).get("position_consistent"),
            "human_review_escalations": len(res.get("review_ids", [])),
            "evidence": (res.get("evidence") or {}).get("metrics", {}),
            "story_audit": (sj.get("scores") or {}).get(winner, {}).get("auto") if winner else None,
            "script_audit": (pj.get("scores") or {}).get((pj.get("decision") or {}).get("winner"), {}).get("auto"),
            "podcast": (res.get("audio") or {}).get("metrics"),
        }

    # ------------------------------------------------------------------ nodes
    async def load_learner_state(self, s: PipelineState) -> dict:
        rt = self.rt
        mod = safeguards.moderate_request(f"{s['topic']} {s.get('goal', '')}")
        if not mod["allowed"]:
            self.emit(s, "learner", mod["reason"])
            return {"blocked": mod["reason"]}
        snap = rt.learner.snapshot(s["learner_id"], s["topic"])
        sensitive = safeguards.sensitive_domain(s["topic"])
        ranking = rt.learner.rank_forms(s["learner_id"], snap, s["topic"], bool(sensitive))
        if s["mode"] == "review":
            used = set(rt.graphs.learner(s["learner_id"]).nodes.get(slugify(s["topic"]), {}).get("contexts_used", []))
            ranking = [r for r in ranking if r["form"] not in used] or ranking  # new narrative context
        delivery = rt.learner.delivery_profile(snap)
        summary = rt.learner.summary_text(snap)
        focus = snap["k"].get("focus") or {}
        if focus.get("confusion", 0) > 0.5:
            summary += "; recent signals suggest confusion on this topic — use an alternative explanation"
        if s.get("goal"):
            summary += f"; learner's goal: {s['goal']}"
        memories = rt.store.recall(s["learner_id"], s["topic"], k=2)
        feats = rt.learner.features(snap, s["topic"], bool(sensitive)).tolist()
        self.emit(s, "learner", f"Learner state loaded: {summary}", delivery=delivery,
                  form_ranking=ranking[:4], snapshot={k: snap[k] for k in ("c", "e", "x")})
        return {"snapshot": snap, "learner_summary": summary, "delivery": delivery, "form_ranking": ranking,
                "sensitive": sensitive, "memories": memories, "features": feats}

    def _review_evidence(self, s: PipelineState) -> dict | None:
        """Spaced reviews reuse the claims verified in earlier sessions (no new extraction)."""
        node = self.rt.graphs.learner(s["learner_id"]).nodes.get(slugify(s["topic"]), {})
        texts = node.get("claims") or []
        if s["mode"] != "review" or not texts:
            return None
        passages = [{**p.to_dict(), "n": i + 1} for i, p in enumerate(self.rt.store.search(s["topic"], k=6))]
        claims = []
        for i, t in enumerate(texts[: s["cfg"]["max_claims"]]):
            best = max(passages, key=lambda p: support(t, p["text"]), default=None)
            sup = support(t, best["text"]) if best else 0.0
            claims.append({"id": i + 1, "text": t, "passage_ids": [best["n"]] if best else [], "cited_support": sup,
                           "best_support": sup, "best_passage": best["n"] if best else None, "citation_correct": True,
                           "verified": True, "status": "verified",
                           "citation": {"title": best["title"], "url": best["url"], "passage": best["n"], "tier": best["tier"]}
                           if best else {"title": "earlier session", "url": "", "passage": None, "tier": 0.5}})
        metrics = {"claim_source_support": round(sum(c["best_support"] for c in claims) / len(claims), 3),
                   "citation_correctness": 1.0, "unsupported_claim_rate": 0.0, "evidence_coverage": None,
                   "source_quality": None, "n_claims": len(claims), "reused": True}
        return {"passages": passages, "claims": claims, "key_terms": [s["topic"]], "metrics": metrics,
                "retrieval": {"query": s["topic"], "reused_from_memory": True}}

    async def council_plan(self, s: PipelineState) -> dict:
        self.emit(s, "council", "Evidence Council convened: grounding, independent review, debate, consensus.")
        evidence = s.get("evidence_override") or self._review_evidence(s)
        out = await self.rt.council.plan({
            "session_id": s["session_id"], "topic": s["topic"], "learner": s["snapshot"],
            "learner_summary": s["learner_summary"], "delivery": s["delivery"], "cfg": s["cfg"],
            "form_ranking": s["form_ranking"], "sensitive": s["sensitive"], **({"evidence": evidence} if evidence else {}),
        })
        ev = out["evidence"]
        if not s["sensitive"]:  # passages can reveal a safety-critical domain the topic name hides
            dom = safeguards.sensitive_domain(s["topic"], " ".join(p["text"] for p in ev["passages"]))
            if dom:
                out["safety"]["domain"] = dom
                out["brief"]["safety"] = {**out["safety"], "disclaimer": safeguards.disclaimer(dom),
                                          "fiction_allowed": False, "require_human_review": True}
        council = {k: out.get(k) for k in ("member_views", "debate", "consensus", "adversarial", "safety")}
        council["trace"] = out["trace"]
        self.emit(s, "brief", f"Pedagogical brief ready: {out['brief']['narrative_form']} / {out['brief']['strategy']}.",
                  brief={k: out["brief"][k] for k in ("big_idea", "narrative_form", "explanation_depth", "strategy",
                                                      "learning_objectives", "misconceptions")},
                  claims=[{"id": c["id"], "text": c["text"], "status": c["status"], "citation": c["citation"]} for c in ev["claims"]])
        return {"evidence": ev, "brief": out["brief"], "council": council}

    async def prequestions(self, s: PipelineState) -> dict:
        if not s["evidence"]["claims"]:
            return {"prequestions": []}
        n = 2 if s["mode"] != "review" else 1
        items = await self.rt.assessment.prequestions(s["brief"], s["evidence"]["claims"], s["learner_summary"], n)
        self.emit(s, "prequestions", "Diagnostic prequestions ready — try them while your story is written.",
                  items=public_items(items))
        return {"prequestions": items}

    def _target_words(self, s: PipelineState) -> int:
        base = s["cfg"]["story_words"]
        depth = {"intro": 0.9, "intermediate": 1.0, "advanced": 1.15}[s["brief"]["explanation_depth"]]
        return int(base * depth * s["delivery"]["length_scale"])

    async def generate_stories(self, s: PipelineState) -> dict:
        n = s["cfg"]["story_candidates"]
        self.emit(s, "stories", f"Generating {n} story candidate(s) with controlled variation.")
        claims = s["evidence"]["claims"]
        stories = await self.rt.stories.generate(s["brief"], claims, s["learner_summary"], n, self._target_words(s),
                                                 s.get("memories"), seed=len(s["topic"]))
        self.emit(s, "stories", "Candidates: " + "; ".join(f"{c['id']} ({c['spec']['form']}, {c['spec']['framing']})" for c in stories),
                  candidates=[{"id": c["id"], "title": c["title"], "spec": c["spec"]} for c in stories])
        return {"stories": stories}

    def _story_ctx(self, s: PipelineState, regenerations: int) -> dict:
        ev = s["evidence"]
        return {"claims": ev["claims"], "passages": ev["passages"], "key_terms": ev.get("key_terms", []),
                "brief": s["brief"], "target_words": self._target_words(s), "regenerations": regenerations,
                "sensitive": (s["brief"].get("safety") or {}).get("domain")}

    async def council_select_story(self, s: PipelineState) -> dict:
        self.emit(s, "story_selection", "Evidence Council judging story candidates.")
        prev = s.get("story_judging") or {}
        out = await self.rt.council.judge({
            "session_id": s["session_id"], "artifact_kind": "story", "candidates": s["stories"],
            "context": self._story_ctx(s, s.get("story_regenerations", 0)), "cfg": s["cfg"],
            "learner": s["snapshot"], "learner_summary": s["learner_summary"], "delivery": s["delivery"],
            "scores": prev.get("scores", {}),
        })
        judging = {k: out[k] for k in ("scores", "pairwise", "critique", "decision")}
        judging["trace"] = prev.get("trace", []) + out["trace"]
        winner = next(c for c in s["stories"] if c["id"] == out["decision"]["winner"])
        upd: dict[str, Any] = {"story_judging": judging}
        if out["decision"]["action"] != "regenerate":
            upd["selected_story"] = winner
            self.emit(s, "story", f"Selected story {winner['id']}: {winner['title']}", story=self._public_story(winner, s))
        return upd

    def _public_story(self, story: dict, s: PipelineState) -> dict:
        claims = {c["id"]: c for c in s["evidence"]["claims"]}
        return {"id": story["id"], "title": story["title"], "text": story["text"], "spec": story["spec"],
                "fictional_elements": story["fictional_elements"], "analogy_mappings": story["analogy_mappings"],
                "facts": [{"id": i, "text": claims[i]["text"], "citation": claims[i]["citation"], "status": claims[i]["status"]}
                          for i in story["claim_ids_used"] if i in claims],
                "disclaimer": (s["brief"].get("safety") or {}).get("disclaimer", "")}

    async def revise_story(self, s: PipelineState) -> dict:
        d = s["story_judging"]["decision"]
        winner = next(c for c in s["stories"] if c["id"] == d["winner"])
        self.emit(s, "stories", f"Revising {winner['id']} to address {len(d['revision_issues'])} council issue(s).")
        revised = await self.rt.stories.revise(winner, d["revision_issues"], s["brief"], s["evidence"]["claims"],
                                               s["learner_summary"], self._target_words(s))
        return {"stories": s["stories"] + [revised], "story_regenerations": s.get("story_regenerations", 0) + 1}

    async def post_assessment(self, s: PipelineState) -> dict:
        if not s["evidence"]["claims"]:
            return {"assessment": []}
        items = await self.rt.assessment.post_assessment(s["brief"], s["evidence"]["claims"], s["selected_story"],
                                                         s["learner_summary"], review=s["mode"] == "review")
        self.emit(s, "assessment", f"{len(items)} assessment items ready (each with a confidence judgment).",
                  items=public_items(items))
        return {"assessment": items}

    async def render_podcast(self, s: PipelineState) -> dict:
        n = s["cfg"]["script_candidates"]
        self.emit(s, "podcast", f"Writing {n} podcast script candidate(s) adapted to the learner's pacing.")
        scripts = await self.rt.podcast.generate(s["selected_story"], s["brief"], s["evidence"]["claims"],
                                                 s["learner_summary"], n)
        return {"scripts": scripts}

    async def council_select_script(self, s: PipelineState) -> dict:
        prev = s.get("script_judging") or {}
        ctx = self._story_ctx(s, s.get("script_regenerations", 0))
        ctx["story_text"] = s["selected_story"]["text"]
        out = await self.rt.council.judge({
            "session_id": s["session_id"], "artifact_kind": "script", "candidates": s["scripts"], "context": ctx,
            "cfg": s["cfg"], "learner": s["snapshot"], "learner_summary": s["learner_summary"],
            "delivery": s["delivery"], "scores": prev.get("scores", {}),
        })
        judging = {k: out[k] for k in ("scores", "pairwise", "critique", "decision")}
        judging["trace"] = prev.get("trace", []) + out["trace"]
        upd: dict[str, Any] = {"script_judging": judging}
        if out["decision"]["action"] != "regenerate":
            upd["selected_script"] = next(c for c in s["scripts"] if c["id"] == out["decision"]["winner"])
            self.emit(s, "script", f"Selected script {upd['selected_script']['id']}.", script=upd["selected_script"])
        return upd

    async def revise_script(self, s: PipelineState) -> dict:
        issues = s["script_judging"]["decision"]["revision_issues"]
        story = dict(s["selected_story"])
        story["text"] += "\n\n(Producer notes to fix: " + "; ".join(i["description"] for i in issues) + ")"
        new = await self.rt.podcast.generate(story, s["brief"], s["evidence"]["claims"], s["learner_summary"], 1)
        new[0]["id"] = f"P{len(s['scripts']) + 1}"
        return {"scripts": s["scripts"] + new, "script_regenerations": s.get("script_regenerations", 0) + 1}

    async def synthesize_audio(self, s: PipelineState) -> dict:
        if not s.get("render_audio", True):
            return {"audio": {"available": False, "reason": "audio rendering disabled for this run"}}
        self.emit(s, "audio", "Synthesising speech (TTS) and assembling the episode.")
        audio = await asyncio.to_thread(self.rt.producer.render, s["selected_script"], s["session_id"])
        if audio.get("available"):
            self.emit(s, "audio", f"Episode ready: {audio['duration_s']} s via {audio['backend']}.", audio=audio)
        else:
            self.emit(s, "audio", f"No audio: {audio.get('reason')}. Transcript is available.", audio=audio)
        return {"audio": audio}

    async def record(self, s: PipelineState) -> dict:
        rt = self.rt
        if s.get("blocked"):
            return {"blocked": s["blocked"]}
        lid, topic = s["learner_id"], s["topic"]
        cid = slugify(topic)
        brief, ev = s["brief"], s["evidence"]
        story = s["selected_story"]
        rt.learner.mark_exposed(lid, cid, topic, story["spec"]["form"], [c["text"] for c in ev["claims"]],
                                brief.get("related_concepts", []), brief.get("prerequisites", []))
        gc = rt.graphs.concepts
        if cid not in gc:
            gc.add_node(cid, kind="concept", label=topic)
        for pre in brief.get("prerequisites", [])[:4]:
            rt.graphs.add_edge(gc, slugify(pre), cid, "prerequisite")
            gc.nodes[slugify(pre)].setdefault("label", pre)
        for rel in brief.get("related_concepts", [])[:5]:
            if slugify(rel) != cid:
                rt.graphs.add_edge(gc, cid, slugify(rel), "semantic")
        rt.graphs.save_concepts()
        # council rankings -> preference data (kept separate from human/outcome data)
        sj = s["story_judging"]
        ranking = sj["decision"]["ranking"]
        by_id = {c["id"]: c for c in s["stories"]}
        for loser in ranking[1:]:
            rt.db.add_preference("story", s["session_id"], f"{topic} | {s['learner_summary']}",
                                 by_id[ranking[0]]["text"], by_id[loser]["text"], "council",
                                 {"winner": ranking[0], "loser": loser,
                                  "composite": [sj["scores"][ranking[0]]["composite"], sj["scores"][loser]["composite"]]})
        # human-review escalation
        review_ids = []
        for kind, judging, artifact in (("story", sj, story), ("script", s["script_judging"], s["selected_script"])):
            d = judging["decision"]
            if d["human_review"]:
                rid = rt.db.enqueue_review(kind, s["session_id"], lid, "; ".join(d["escalate"]), {
                    "topic": topic, "artifact": artifact, "scores": judging["scores"], "critique": judging["critique"],
                    "candidates": [c["id"] for c in (s["stories"] if kind == "story" else s["scripts"])]},
                    priority=2 if any("safety" in e for e in d["escalate"]) else 1)
                review_ids.append(rid)
        snap = rt.learner.snapshot(lid, topic)
        recs = rt.recommender.recommend(snap, k=5)
        self.emit(s, "record", f"Recorded session; {len(review_ids)} item(s) sent to human review.",
                  recommendations=recs)
        return {"recommendations": recs, "review_ids": review_ids}

    # ------------------------------------------------------------------ learner interactions
    def _session(self, session_id: str) -> dict:
        res = self.get(session_id)
        if not res:
            raise KeyError(session_id)
        return res

    async def answer(self, session_id: str, item_id: str, response: Any, confidence: int | None = None,
                     latency_ms: int | None = None, attempt: int = 1) -> dict:
        rt = self.rt
        res = self._session(session_id)
        lid = res["learner_id"]
        items = {i["id"]: i for i in (res.get("prequestions") or []) + (res.get("assessment") or [])}
        item = items[item_id]
        pre = item["type"] == "prequestion"
        grade = await rt.assessment.grade(item, response, res.get("learner_summary", ""))
        changes = rt.learner.record_answer(
            lid, item["concept"], item["concept_label"], score=grade["score"], confidence=confidence,
            latency_ms=latency_ms, item_type=item["type"], item_kind=item["format"], stem=item["stem"],
            session_id=session_id, item_id=item_id, misconception=grade.get("misconception"), before_instruction=pre)
        rt.db.add_answer(session_id=session_id, learner_id=lid, item_id=item_id, concept=item["concept"],
                         item_type=item["type"], score=grade["score"], confidence=confidence, latency_ms=latency_ms,
                         attempt=attempt, response=str(response)[:2000])
        awarded = []
        if not pre:
            if attempt > 1 and grade["correct"]:
                awarded.append(("revision", rt.gamification.award(lid, "revision", f"revised {item_id}")))
            elif item["format"] == "open":
                awarded.append(("self_explanation", rt.gamification.award(lid, "self_explanation", item_id, grade["score"])))
            elif grade["correct"]:
                awarded.append(("retrieval_correct", rt.gamification.award(lid, "retrieval_correct", item_id)))
            else:
                awarded.append(("retrieval_attempt", rt.gamification.award(lid, "retrieval_attempt", item_id)))
            if changes.get("misconception_weakened"):
                awarded.append(("misconception_fixed", rt.gamification.award(lid, "misconception_fixed", item_id)))
            if res.get("mode") == "review" and grade["correct"]:
                awarded.append(("review_on_time", rt.gamification.award(lid, "review_on_time", item["concept"])))
        else:
            awarded.append(("retrieval_attempt", rt.gamification.award(lid, "retrieval_attempt", f"prequestion {item_id}")))
        snap = rt.learner.snapshot(lid)
        mastered = sum(1 for c in snap["k"]["concepts"].values() if c["mastery"] >= 0.8)
        badges = rt.gamification.check_badges(lid, mastered)
        out = {"item_id": item_id, **grade, "learner_update": changes,
               "points": [{"kind": k, "amount": a} for k, a in awarded if a], "new_badges": badges,
               "can_retry": not grade["correct"] and attempt < 2 and item["format"] == "mcq",
               "reveal_after_story": pre}
        if pre:
            out["feedback"] = ("Thanks — keep this question in mind while you read. " if not grade["correct"] else "Nice! ") + \
                              "We'll explain it in the story."
            out["deferred_feedback"] = grade["feedback"]
        answers = res.setdefault("answers", {})
        if item_id not in answers:  # outcome metrics use first attempts only; revisions are tracked separately
            answers[item_id] = {"score": grade["score"], "confidence": confidence, "attempt": attempt}
            if pre:  # shown at the end of the lesson, even after a page refresh
                answers[item_id]["feedback"] = grade["feedback"]
        else:
            answers[item_id]["revised_score"] = grade["score"]
        post_ids = [i["id"] for i in res.get("assessment") or []]
        if post_ids and all(i in answers for i in post_ids) and not res.get("outcome_logged"):
            out["session_outcome"] = self._close_loop(res)
        nudge = rt.gamification.motivation_check(lid, rt.learner.state(lid))
        if nudge:
            st = rt.learner.state(lid)
            st["competitive"] = False
            rt.db.put_state(lid, st)
            out["gamification_notice"] = nudge
        rt.db.update_session_result(session_id, res)
        return out

    def _close_loop(self, res: dict) -> dict:
        """Quiz finished: compute the learning outcome, update the bandit, store memory and outcome data."""
        rt = self.rt
        lid = res["learner_id"]
        answers = res["answers"]
        pre = [answers[i["id"]]["score"] for i in res.get("prequestions") or [] if i["id"] in answers]
        post = [answers[i["id"]]["score"] for i in res.get("assessment") or []]
        pre_acc = sum(pre) / len(pre) if pre else None
        post_acc = sum(post) / max(1, len(post))
        engagement = rt.learner.state(lid)["engagement"]
        gain = max(0.0, post_acc - pre_acc) if pre_acc is not None else 0.0
        reward = round(0.6 * post_acc + 0.2 * gain + 0.2 * engagement, 3)
        form = res["selected_story"]["spec"]["form"]
        if res.get("features"):
            rt.learner.bandit_update(lid, res["features"], form, reward)
        rt.db.execute("INSERT INTO outcomes(session_id,learner_id,arm,reward,details_json,ts) VALUES(?,?,?,?,?,?)",
                      (res["session_id"], lid, form, reward,
                       json.dumps({"pre_acc": pre_acc, "post_acc": post_acc, "engagement": engagement}),
                       time.time()))
        if post_acc >= 0.6:
            rt.store.add_memory(lid, f"For {res['topic']}, a {form.replace('_', ' ')} story with a "
                                     f"{res['brief']['analogy_domain']} analogy worked well (quiz {post_acc:.0%}).",
                                {"session": res["session_id"]})
        res["outcome_logged"] = True
        res["outcome"] = {"pre_accuracy": pre_acc, "post_accuracy": round(post_acc, 3), "reward": reward, "arm": form}
        return res["outcome"]
