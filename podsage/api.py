"""FastAPI service for PODSAGE.

Start with:  uvicorn podsage.api:app --port 8000   (or ./run.sh)
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .evaluation import harness
from .orchestrator import public_items
from .runtime import Runtime
from .storage.db import new_id
from .textutils import slugify

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
STATIC = Path(__file__).parent / "static"
rt: Runtime | None = None
startup_info: dict = {}
eval_jobs: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    global rt, startup_info
    rt = Runtime()
    startup_info = await rt.startup()
    logging.getLogger("podsage").info("PODSAGE ready: %s", startup_info)
    yield
    await rt.shutdown()


app = FastAPI(title="PODSAGE", version="0.1.0", lifespan=lifespan,
              description="Stateful multi-agent framework for adaptive educational stories and conversational podcasts.")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def R() -> Runtime:
    assert rt is not None
    return rt


# ------------------------------------------------------------------ models
class LearnerIn(BaseModel):
    id: str | None = None
    name: str
    age: int = 16
    reading_grade: int = 9
    interests: list[str] = []
    accessibility: list[str] = []
    time_budget_min: int = 10
    desired_challenge: str = "balanced"
    podcast_speed: float = 1.0
    humor: bool = True
    consent: dict = Field(default_factory=lambda: {"store_behavior": 1, "store_content": 1, "leaderboard": 0})


class SessionIn(BaseModel):
    learner_id: str
    topic: str
    goal: str = ""
    profile: str | None = None
    render_audio: bool = True


class AnswerIn(BaseModel):
    item_id: str
    response: Any
    confidence: int | None = Field(default=None, ge=1, le=5)
    latency_ms: int | None = None
    attempt: int = 1


class EventIn(BaseModel):
    session_id: str | None = None
    type: str
    concept: str | None = None
    label: str | None = None
    payload: dict = {}


class ClarifyIn(BaseModel):
    concept: str
    confused: bool


class FeedbackIn(BaseModel):
    rating: int | None = Field(default=None, ge=1, le=5)
    comment: str = ""
    preferred: str | None = None  # candidate id the learner preferred
    rejected: str | None = None


class SourceEvalIn(BaseModel):
    learner_id: str
    claim_id: int
    verdict: str  # supports | does_not_support | unsure


class StudioIn(BaseModel):
    learner_id: str
    concept: str
    text: str
    render_audio: bool = False


class ReviewDecisionIn(BaseModel):
    status: str  # approved | rejected | corrected
    reviewer: str = "moderator"
    notes: str = ""
    correction: str = ""
    ranking: list[str] = []


class RatingIn(BaseModel):
    session_id: str
    target: str  # podcast | story
    rater: str = "anonymous"
    ratings: dict


class EvalIn(BaseModel):
    topic: str
    profiles: list[str] | None = None
    audio: bool = False
    profile: str = "fast"


class SourceIn(BaseModel):
    title: str
    text: str
    url: str = ""


# ------------------------------------------------------------------ pages
@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/media/{name}")
async def media(name: str) -> FileResponse:
    p = (R().settings.media_dir / name).resolve()
    if not p.is_file() or p.parent != R().settings.media_dir.resolve():
        raise HTTPException(404)
    return FileResponse(p, media_type="audio/mpeg" if p.suffix == ".mp3" else "audio/wav")


@app.get("/api/health")
async def health() -> dict:
    r = R()
    return {"llm": r.llm.status, "llm_backend": r.llm.backend, "model": r.settings.default_model,
            "tts": r.tts.status, "profile": r.settings.profile, "web_retrieval": r.settings.web_retrieval,
            "sources": len(r.store.sources()), "startup": startup_info}


# ------------------------------------------------------------------ learners
@app.get("/api/learners")
async def learners() -> list[dict]:
    return [{"id": l["id"], "name": l["name"], "profile": l["profile"]} for l in R().db.list_learners()
            if not l["id"].startswith("cf_")]


@app.post("/api/learners")
async def create_learner(body: LearnerIn) -> dict:
    lid = body.id or slugify(body.name)[:20] + "-" + new_id()[:4]
    prof = body.model_dump(exclude={"id", "consent", "podcast_speed", "humor"})
    prof["prefs"] = {"podcast_speed": body.podcast_speed, "humor": body.humor}
    R().learner.create_learner(lid, prof, body.consent)
    return {"id": lid, "profile": R().learner.profile(lid)}


@app.get("/api/learners/{lid}/state")
async def learner_state(lid: str) -> dict:
    r = R()
    try:
        snap = r.learner.snapshot(lid)
    except KeyError:
        raise HTTPException(404, "unknown learner")
    st = r.learner.state(lid)
    mastery = {c: v["mastery"] for c, v in snap["k"]["concepts"].items()}
    return {"state": snap, "consent": r.db.get_consent(lid), "due_reviews": r.learner.due_reviews(lid),
            "gamification": r.gamification.summary(lid, st.get("competitive", True), mastery),
            "pending_clarification": st.get("pending_clarification"),
            "bandit_affinity": st.get("form_affinity", {}),
            "sessions": r.db.list_sessions(lid, 20)}


@app.get("/api/learners/{lid}/graph")
async def learner_graph(lid: str) -> dict:
    return R().graphs.export(f"learner_{lid}")


@app.put("/api/learners/{lid}/consent")
async def set_consent(lid: str, body: dict) -> dict:
    return R().db.set_consent(lid, **body)


@app.post("/api/learners/{lid}/clock")
async def clock(lid: str, body: dict) -> dict:
    """Demo helper: advance the learner's clock to show forgetting and spaced review."""
    off = R().learner.advance_clock(lid, float(body.get("days", 1)))
    return {"clock_offset_days": off, "due_reviews": R().learner.due_reviews(lid)}


@app.get("/api/learners/{lid}/recommendations")
async def recommendations(lid: str) -> list[dict]:
    return R().recommender.recommend(R().learner.snapshot(lid), k=5)


@app.get("/api/learners/{lid}/reviews")
async def reviews(lid: str) -> list[dict]:
    return R().learner.due_reviews(lid)


@app.post("/api/learners/{lid}/reviews/{concept}/start")
async def start_review(lid: str, concept: str) -> dict:
    node = R().graphs.learner(lid).nodes.get(concept)
    if not node:
        raise HTTPException(404, "unknown concept")
    sid = R().orchestrator.start(lid, node.get("label", concept), mode="review")
    return {"session_id": sid}


@app.post("/api/learners/{lid}/events")
async def learner_event(lid: str, body: EventIn) -> dict:
    return R().learner.observe_event(lid, body.session_id, body.type, body.concept, body.label, body.payload)


@app.post("/api/learners/{lid}/clarify")
async def clarify(lid: str, body: ClarifyIn) -> dict:
    return R().learner.resolve_clarification(lid, body.concept, body.confused)


# ------------------------------------------------------------------ sessions
@app.post("/api/sessions")
async def start_session(body: SessionIn) -> dict:
    r = R()
    if not r.db.get_learner(body.learner_id):
        raise HTTPException(404, "unknown learner")
    sid = r.orchestrator.start(body.learner_id, body.topic, body.goal, "learn", body.profile, body.render_audio)
    return {"session_id": sid}


@app.get("/api/sessions")
async def list_sessions(learner_id: str | None = None) -> list[dict]:
    return R().db.list_sessions(learner_id)


def _public_session(res: dict) -> dict:
    out = {k: v for k, v in res.items() if k not in ("prequestions", "assessment", "traceback", "snapshot")}
    out["prequestions"] = public_items(res.get("prequestions"))
    out["assessment"] = public_items(res.get("assessment"))
    if res.get("selected_story") and res.get("evidence"):
        out["story_view"] = R().orchestrator._public_story(res["selected_story"], res)  # type: ignore[arg-type]
    return out


@app.get("/api/sessions/{sid}")
async def get_session(sid: str) -> dict:
    res = R().orchestrator.get(sid)
    if not res:
        raise HTTPException(404)
    return _public_session(res)


@app.get("/api/sessions/{sid}/events")
async def session_events(sid: str, start: int = 0) -> StreamingResponse:
    async def gen():
        async for ev in R().bus.stream(sid, start):
            yield f"data: {json.dumps(ev, default=str)}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/sessions/{sid}/answers")
async def answer(sid: str, body: AnswerIn) -> dict:
    try:
        return await R().orchestrator.answer(sid, body.item_id, body.response, body.confidence, body.latency_ms, body.attempt)
    except KeyError as e:
        raise HTTPException(404, f"unknown session or item: {e}")


@app.post("/api/sessions/{sid}/feedback")
async def feedback(sid: str, body: FeedbackIn) -> dict:
    r = R()
    res = r.orchestrator.get(sid)
    if not res:
        raise HTTPException(404)
    out: dict = {}
    if body.rating:
        out = r.learner.observe_event(res["learner_id"], sid, "rating", None, None, {"value": body.rating})
        r.db.execute("INSERT INTO human_ratings(session_id,target,rater,ratings_json,ts) VALUES(?,?,?,?,?)",
                     (sid, "story", res["learner_id"], json.dumps({"overall": body.rating, "comment": body.comment}), time.time()))
    if body.preferred and body.rejected:
        by_id = {c["id"]: c for c in res.get("stories", [])}
        if body.preferred in by_id and body.rejected in by_id:
            r.db.add_preference("story", sid, res["topic"], by_id[body.preferred]["text"], by_id[body.rejected]["text"],
                                "human", {"rater": res["learner_id"]})
            out["preference_recorded"] = True
    return out


@app.post("/api/sessions/{sid}/sources/evaluate")
async def evaluate_source(sid: str, body: SourceEvalIn) -> dict:
    r = R()
    r.db.execute("INSERT INTO source_evaluations(learner_id,session_id,claim_id,verdict,ts) VALUES(?,?,?,?,?)",
                 (body.learner_id, sid, body.claim_id, body.verdict, time.time()))
    pts = r.gamification.award(body.learner_id, "source_evaluation", f"claim {body.claim_id}: {body.verdict}")
    r.learner.observe_event(body.learner_id, sid, "source_opened", None)
    snap = r.learner.snapshot(body.learner_id)
    badges = r.gamification.check_badges(body.learner_id, sum(1 for c in snap["k"]["concepts"].values() if c["mastery"] >= 0.8))
    if body.verdict == "does_not_support":
        res = r.orchestrator.get(sid) or {}
        claim = next((c for c in (res.get("evidence") or {}).get("claims", []) if c["id"] == body.claim_id), None)
        r.db.enqueue_review("claim", sid, body.learner_id, "learner disputes claim-source support",
                            {"claim": claim}, priority=1)
    return {"points": pts, "new_badges": badges}


# ------------------------------------------------------------------ studio
@app.post("/api/studio")
async def studio(body: StudioIn) -> dict:
    r = R()
    snap = r.learner.snapshot(body.learner_id, body.concept)
    node = r.graphs.learner(body.learner_id).nodes.get(slugify(body.concept), {})
    claims = [{"id": i + 1, "text": t, "citation": {}} for i, t in enumerate(node.get("claims", []))]
    review = await r.studio.review(body.concept, body.text, claims, r.learner.summary_text(snap))
    fb = review["feedback"]
    pts = r.gamification.award(body.learner_id, "studio_creation", body.concept, 0.5 + fb["quality"])
    r.learner.record_answer(body.learner_id, slugify(body.concept), body.concept, score=fb["quality"], confidence=None,
                            latency_ms=None, item_type="self_explanation", item_kind="open", stem=body.concept,
                            session_id="studio", item_id="studio")
    sid = new_id("st_")
    audio = None
    if body.render_audio:
        delivery = r.learner.delivery_profile(snap)
        brief = {"topic": body.concept, "key_terms": [body.concept], "explanation_depth": "intro", "delivery": delivery,
                 "prediction_prompt": f"What do you already know about {body.concept}?", "big_idea": review["text"][:200]}
        story = {"title": f"{snap['name']} explains {body.concept}", "text": review["text"]}
        script = (await r.podcast.generate(story, brief, claims or [{"id": 1, "text": review["text"][:300]}],
                                           r.learner.summary_text(snap), 1))[0]
        audio = await asyncio.to_thread(r.producer.render, script, sid)
    r.db.execute("INSERT INTO studio(id,learner_id,concept,text,feedback_json,status,audio,created_at) VALUES(?,?,?,?,?,?,?,?)",
                 (sid, body.learner_id, body.concept, review["text"], json.dumps(fb), "pending_moderation",
                  (audio or {}).get("url"), time.time()))
    rid = r.db.enqueue_review("studio", sid, body.learner_id, "learner-created content (moderation before sharing)",
                              {"concept": body.concept, "text": review["text"], "feedback": fb}, priority=1)
    snap = r.learner.snapshot(body.learner_id)
    badges = r.gamification.check_badges(body.learner_id, sum(1 for c in snap["k"]["concepts"].values() if c["mastery"] >= 0.8))
    return {"id": sid, "feedback": fb, "points": pts, "new_badges": badges, "review_id": rid, "audio": audio}


@app.get("/api/studio")
async def studio_list(learner_id: str | None = None) -> list[dict]:
    q = "SELECT * FROM studio" + (" WHERE learner_id=?" if learner_id else "") + " ORDER BY created_at DESC"
    rows = R().db.query(q, (learner_id,) if learner_id else ())
    for row in rows:
        row["feedback"] = json.loads(row.pop("feedback_json") or "{}")
    return rows


# ------------------------------------------------------------------ human review & preference data
@app.get("/api/review")
async def review_queue(status: str = "pending") -> list[dict]:
    rows = R().db.query("SELECT * FROM review_queue WHERE status=? ORDER BY priority DESC, created_at", (status,))
    for row in rows:
        row["payload"] = json.loads(row.pop("payload_json") or "{}")
        row["decision"] = json.loads(row.pop("decision_json") or "null")
    return rows


@app.post("/api/review/{rid}/decision")
async def review_decision(rid: str, body: ReviewDecisionIn) -> dict:
    r = R()
    row = r.db.one("SELECT * FROM review_queue WHERE id=?", (rid,))
    if not row:
        raise HTTPException(404)
    r.db.execute("UPDATE review_queue SET status=?, reviewer=?, decision_json=?, decided_at=? WHERE id=?",
                 (body.status, body.reviewer, body.model_dump_json(), time.time(), rid))
    payload = json.loads(row["payload_json"] or "{}")
    n_pref = 0
    if row["kind"] == "story" and len(body.ranking) >= 2:
        res = r.orchestrator.get(row["session_id"]) or {}
        by_id = {c["id"]: c for c in res.get("stories", [])}
        ranked = [i for i in body.ranking if i in by_id]
        for loser in ranked[1:]:
            r.db.add_preference("story", row["session_id"], payload.get("topic", ""), by_id[ranked[0]]["text"],
                                by_id[loser]["text"], "human", {"reviewer": body.reviewer})
            n_pref += 1
    if body.correction:
        art = payload.get("artifact") or {}
        original = art.get("text") or payload.get("text") or "\n".join(
            f"{t['speaker']}: {t['text']}" for seg in art.get("segments", []) for t in seg["turns"])
        r.db.add_preference(row["kind"], row["session_id"], payload.get("topic", payload.get("concept", "")),
                            body.correction, original, "human", {"reviewer": body.reviewer, "type": "correction"})
        n_pref += 1
    if row["kind"] == "studio":
        r.db.execute("UPDATE studio SET status=? WHERE id=?", (body.status, row["session_id"]))
    return {"ok": True, "preferences_added": n_pref}


@app.get("/api/preferences/export", response_class=PlainTextResponse)
async def export_preferences(sources: str = "human,outcome") -> str:
    """JSONL for preference optimisation. Only human preferences and observed learning
    outcomes are exported by default; council rankings are opt-in (sources=council)."""
    srcs = [s.strip() for s in sources.split(",") if s.strip()]
    lines = []
    if set(srcs) - {"outcome"}:
        rows = R().db.query(f"SELECT * FROM preferences WHERE source IN ({','.join('?' * len(srcs))}) ORDER BY id", srcs)
        lines += [json.dumps({"type": "pairwise", "prompt": r["context"], "chosen": r["chosen"], "rejected": r["rejected"],
                              "source": r["source"], "kind": r["kind"], "meta": json.loads(r["meta_json"] or "{}")}) for r in rows]
    if "outcome" in srcs:
        rows = R().db.query("SELECT * FROM outcomes ORDER BY id")
        lines += [json.dumps({"type": "outcome", "session_id": r["session_id"], "arm": r["arm"], "reward": r["reward"],
                              "details": json.loads(r["details_json"] or "{}")}) for r in rows]
    return "\n".join(lines)


@app.get("/api/preferences/stats")
async def preference_stats() -> list[dict]:
    return R().db.query("SELECT source, kind, COUNT(*) n FROM preferences GROUP BY source, kind")


# ------------------------------------------------------------------ evaluation
@app.post("/api/ratings")
async def add_rating(body: RatingIn) -> dict:
    R().db.execute("INSERT INTO human_ratings(session_id,target,rater,ratings_json,ts) VALUES(?,?,?,?,?)",
                   (body.session_id, body.target, body.rater, json.dumps(body.ratings), time.time()))
    return harness.human_rating_summary(R())


@app.get("/api/ratings/summary")
async def rating_summary() -> dict:
    return harness.human_rating_summary(R())


@app.post("/api/eval/run")
async def eval_run(body: EvalIn) -> dict:
    jid = new_id("ev_")
    eval_jobs[jid] = {"status": "running", "log": [], "topic": body.topic}

    async def job():
        try:
            rep = await harness.run_counterfactual(R(), body.topic, body.profiles, body.audio, body.profile,
                                                   log=lambda m: eval_jobs[jid]["log"].append(m))
            paths = harness.save_report(R(), rep)
            eval_jobs[jid].update(status="complete", report=rep, paths=paths, markdown=harness.to_markdown(rep))
        except Exception as e:
            logging.exception("eval failed")
            eval_jobs[jid].update(status="error", error=str(e))
    asyncio.create_task(job())
    return {"job_id": jid}


@app.get("/api/eval/jobs/{jid}")
async def eval_job(jid: str) -> dict:
    if jid not in eval_jobs:
        raise HTTPException(404)
    return eval_jobs[jid]


@app.get("/api/eval/reports")
async def eval_reports() -> list[dict]:
    d = R().settings.eval_dir
    return [{"name": p.stem, "markdown": p.read_text()} for p in sorted(d.glob("*.md"), reverse=True)[:10]]


@app.get("/api/sessions/{sid}/metrics")
async def session_metrics(sid: str) -> dict:
    res = R().orchestrator.get(sid)
    if not res:
        raise HTTPException(404)
    return res.get("metrics", {})


# ------------------------------------------------------------------ sources
@app.get("/api/sources")
async def sources() -> list[dict]:
    return R().store.sources()


@app.post("/api/sources")
async def add_source(body: SourceIn) -> dict:
    return {"source_id": R().retriever.ingest_text(body.title, body.text, body.url)}
