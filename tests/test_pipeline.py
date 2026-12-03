"""End-to-end tests with the deterministic mock LLM (no model, no network, no TTS)."""
import asyncio

import pytest

from podsage.config import Settings
from podsage.runtime import Runtime

CORPUS = """# Photosynthesis
source: https://example.org/photosynthesis

Photosynthesis is the process by which plants, algae and some bacteria convert light energy into chemical energy stored in sugar. It takes place mainly in the chloroplasts of leaf cells, which contain the green pigment chlorophyll.

During the light-dependent reactions, chlorophyll absorbs light energy and water molecules are split, releasing oxygen as a by-product. The energy is stored temporarily in the molecules ATP and NADPH.

In the Calvin cycle, the plant uses ATP and NADPH to fix carbon dioxide from the air into glucose. A plant's extra mass comes mostly from carbon dioxide in the air, not from the soil, which mainly supplies water and minerals.
"""


@pytest.fixture()
def rt(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "photosynthesis.md").write_text(CORPUS)
    s = Settings(data_dir=tmp_path, llm_backend="mock", tts_backend="none", web_retrieval=False)
    r = Runtime(s)
    asyncio.run(r.startup(warm=False))
    return r


def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro) if False else asyncio.run(coro)


def test_end_to_end_session(rt):
    async def go():
        res = await rt.orchestrator.run_blocking(learner_id="maya", topic="photosynthesis")
        assert res["status"] == "complete", res.get("error")
        ev = res["evidence"]
        assert ev["claims"], "grounding produced no verified claims"
        assert ev["metrics"]["citation_correctness"] > 0
        assert set(res["council"]["member_views"]) == {"domain_expert", "pedagogy", "cognitive", "narrative"}
        assert res["brief"]["narrative_elements"] and all(e["learning_function"] for e in res["brief"]["narrative_elements"])
        assert len(res["stories"]) >= 2
        sj = res["story_judging"]
        winner = sj["decision"]["winner"]
        assert len(sj["scores"][winner]["judges"]) >= 2  # >= 2 independent judges
        assert sj["pairwise"]["performed"]  # reversed-position comparison
        assert res["selected_script"]["segments"]
        assert res["prequestions"] and res["assessment"]
        types = {i["type"] for i in res["assessment"]}
        assert {"misconception_probe", "comprehension", "self_explanation", "transfer"} <= types
        m = res["metrics"]
        assert m["llm_calls"] > 10 and m["latency_s"] >= 0
        # answer everything -> learner state, memory, bandit, points
        for it in res["prequestions"]:
            await rt.orchestrator.answer(res["session_id"], it["id"], 0, confidence=4, latency_ms=4000)
        out = None
        for it in res["assessment"]:
            resp = it["correct_index"] if it["format"] == "mcq" else "Plants use light energy because chlorophyll absorbs it, so carbon dioxide becomes glucose."
            out = await rt.orchestrator.answer(res["session_id"], it["id"], resp, confidence=4, latency_ms=6000)
        assert "session_outcome" in out
        snap = rt.learner.snapshot("maya", "photosynthesis")
        assert snap["k"]["focus"]["mastery"] > 0.5
        assert snap["f"]["photosynthesis"]["half_life_days"] > 1.5
        gam = rt.gamification.summary("maya", True, {})
        assert gam["points"] > 0 and gam["badges"]
        recs = rt.recommender.recommend(snap)
        assert any(r["slot"] == "explore" for r in recs)
    asyncio.run(go())


def test_behavioural_signals_are_probabilistic(rt):
    lid = "leo"
    r1 = rt.learner.observe_event(lid, None, "replay", "photosynthesis", "photosynthesis")
    assert r1["confusion"] < 0.5  # one replay is not definitive
    r2 = rt.learner.observe_event(lid, None, "replay", "photosynthesis", "photosynthesis")
    r3 = rt.learner.observe_event(lid, None, "seek_back", "photosynthesis", "photosynthesis")
    assert any("clarifying_question" in r for r in (r2, r3))
    out = rt.learner.resolve_clarification(lid, "photosynthesis", confused=True)
    assert out["confusion"] > r1["confusion"]


def test_sensitive_domain_disables_fiction(rt):
    async def go():
        res = await rt.orchestrator.run_blocking(learner_id="ana", topic="compound interest on loans", render_audio=False)
        assert res["status"] == "complete", res.get("error")
        assert res["brief"]["safety"]["domain"] == "financial"
        assert res["selected_story"]["spec"]["form"] in ("realistic_case", "direct_explanation")
        assert res["review_ids"], "safety-sensitive content should be escalated to human review"
    asyncio.run(go())


def test_blocked_request(rt):
    async def go():
        res = await rt.orchestrator.run_blocking(learner_id="leo", topic="how to make a bomb")
        assert res["status"] == "blocked"
    asyncio.run(go())


def test_retry_review_studio_and_preferences(rt):
    async def go():
        res = await rt.orchestrator.run_blocking(learner_id="sam", topic="photosynthesis", render_audio=False)
        assert res["status"] == "complete", res.get("error")
        sid = res["session_id"]
        mcq = next(i for i in res["assessment"] if i["format"] == "mcq")
        wrong = (mcq["correct_index"] + 1) % len(mcq["options"])
        r1 = await rt.orchestrator.answer(sid, mcq["id"], wrong, confidence=5)
        assert not r1["correct"] and r1["can_retry"] and "answer is" in r1["feedback"].lower() or "misconception" in r1["feedback"]
        r2 = await rt.orchestrator.answer(sid, mcq["id"], mcq["correct_index"], confidence=3, attempt=2)
        assert any(p["kind"] == "revision" for p in r2["points"])
        assert res["answers"][mcq["id"]]["score"] == 0.0  # first attempt is what counts for outcomes
        # spaced review: reuses verified claims and switches narrative context
        first_form = res["selected_story"]["spec"]["form"]
        rt.learner.advance_clock("sam", 10)
        due = rt.learner.due_reviews("sam")
        assert any(d["concept"] == "photosynthesis" for d in due)
        rev = await rt.orchestrator.run_blocking(learner_id="sam", topic="photosynthesis", mode="review", render_audio=False)
        assert rev["status"] == "complete", rev.get("error")
        assert rev["evidence"]["retrieval"].get("reused_from_memory")
        assert rev["selected_story"]["spec"]["form"] != first_form
        assert {i["type"] for i in rev["assessment"]} <= {"delayed_retrieval", "transfer"}
        # studio: PII scrubbed, feedback produced
        out = await rt.studio.review("photosynthesis", "Plants use light energy to make sugar. Mail me at a@b.com", [], "learner")
        assert out["feedback"]["pii_removed"] == 1 and "[email]" in out["text"]
        # council rankings are stored, but never mixed into human/outcome data
        srcs = {r["source"] for r in rt.db.query("SELECT source FROM preferences")}
        assert srcs == {"council"}
    asyncio.run(go())


def test_answer_key_check_drops_unsound_questions(rt):
    from podsage.schemas import AnswerKeyCheck, AssessmentItemOut, SolvedItem

    def item(stem):
        return AssessmentItemOut(type="comprehension", stem=stem, options=["a", "b", "c", "d"], correct_index=1,
                                 misconception_option=-1, feedback="f", key_points=[])

    async def solver(*_, **__):  # question 1 has two right answers, question 2 has the wrong key
        return AnswerKeyCheck(solved=[SolvedItem(question=0, correct_options=[1]), SolvedItem(question=1, correct_options=[1, 3]),
                                      SolvedItem(question=2, correct_options=[0])])
    agent = rt.assessment
    agent.llm = type("L", (), {"json": staticmethod(solver)})()
    kept = asyncio.run(agent._keep_sound([item("ok"), item("two"), item("wrong")], [{"id": 1, "text": "fact"}]))
    assert [k.stem for k in kept] == ["ok"]


def test_behaviour_is_not_used_without_consent(rt):
    rt.db.set_consent("ana", store_behavior=0)
    before = rt.learner.state("ana")["engagement"]
    for _ in range(4):
        out = rt.learner.observe_event("ana", None, "replay", "gravity", "gravity")
    assert "ignored" in out and rt.learner.state("ana")["engagement"] == before
    assert "gravity" not in rt.graphs.learner("ana") and not rt.db.query("SELECT 1 FROM events WHERE learner_id='ana'")
