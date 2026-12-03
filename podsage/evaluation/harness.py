"""Component-level evaluation harness.

Evaluates modules before any claim about educational effectiveness:
  * Evidence & factuality  (claim-source support, citation correctness, unsupported-claim rate,
                            evidence coverage, source quality, unresolved contradictions)
  * Pedagogical & narrative quality via a 14-dimension rubric (LegalStories dims + PODSAGE dims),
    scored independently by >= 2 LLM judges in randomised order, with reversed-position pairwise
    comparisons; disagreement / unsupported claims / safety-sensitive content -> human review.
  * Adaptation via counterfactual learner profiles: the same concept and the SAME verified
    evidence are generated for learners who differ in age, prior knowledge, vocabulary,
    misconceptions, interests, accessibility and desired challenge.
  * Podcast rendering quality (automatic: speaking-rate variance, pauses, speaker consistency,
    optional WER with mlx-whisper) — separate from learning.
  * System performance (latency, LLM calls/tokens, regeneration rate, council disagreement,
    human-review escalation frequency).

Run:  python -m podsage.evaluation.harness --topic "photosynthesis" [--audio] [--profile fast]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

from ..llm import LLM
from ..schemas import RUBRIC_DIMENSIONS, PairwiseChoice, RubricScores
from ..textutils import readability, slugify, support, term_set

COUNTERFACTUAL_PROFILES = {
    "young_novice": {"name": "CF young novice", "age": 10, "reading_grade": 4, "interests": ["soccer", "animals"],
                     "accessibility": [], "desired_challenge": "gentle", "time_budget_min": 10},
    "teen_misconception": {"name": "CF teen with misconception", "age": 15, "reading_grade": 9,
                           "interests": ["video games"], "accessibility": [], "desired_challenge": "balanced",
                           "time_budget_min": 10, "_mastery": 0.35, "_misconception": True},
    "adult_expert": {"name": "CF adult expert", "age": 35, "reading_grade": 14, "interests": ["engineering"],
                     "accessibility": [], "desired_challenge": "stretch", "time_budget_min": 20, "_mastery": 0.85},
    "accessibility": {"name": "CF accessibility needs", "age": 20, "reading_grade": 7, "interests": ["music"],
                      "accessibility": ["slower_speech", "transcript", "dyslexia_friendly"],
                      "desired_challenge": "balanced", "time_budget_min": 5},
}

RUBRIC_GUIDE = (
    "Score each dimension 1-5 (5 best): readability (fits the learner's reading level), relevance (every part serves "
    "the topic), redundancy (5 = no needless repetition), cohesiveness, completeness (covers the core mechanism), "
    "factuality (consistent with verified claims), likeability, believability, causal_clarity (explicit cause-effect "
    "chain), misconception_correction, epistemic_vigilance (signals what is evidence vs. fiction, invites checking), "
    "self_explanation_opportunities, learner_model_fit (fits THIS learner's knowledge, interests, needs), "
    "podcast_renderability (would convert well into a spoken conversation). Then confidence 0-1."
)


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for rank, i in enumerate(order):
            r[i] = rank
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return round(num / den, 3) if den else None


def _asr(rt, res: dict) -> dict:
    from .metrics import asr_wer

    a = res.get("audio") or {}
    if not a.get("available"):
        return {}
    return asr_wer(rt.settings.media_dir / a["file"], res["selected_script"])


class RubricEvaluator:
    """>= 2 independent judges, randomised order, judges never see each other's ratings."""

    JUDGES = [("judge_rigor", 101, "You are an independent evaluator of educational stories. Be strict and specific."),
              ("judge_learner", 202, "You are an independent evaluator representing the learner's perspective.")]

    def __init__(self, llm: LLM):
        self.llm = llm

    async def score(self, items: list[dict], claims: list[dict]) -> dict:
        results: dict[str, dict] = {it["key"]: {"judges": {}} for it in items}
        claims_txt = "\n".join(f"[{c['id']}] {c['text']}" for c in claims)
        for role, seed, persona in self.JUDGES:
            order = items[:]
            random.Random(seed).shuffle(order)
            for it in order:
                auto = it["auto"]

                def fb(auto=auto, role=role) -> RubricScores:
                    rd = auto["readability_fit"]
                    base = {d: 3 for d in RUBRIC_DIMENSIONS}
                    base.update(readability=1 + round(4 * rd), factuality=1 + round(4 * (1 - auto["unsupported_rate"])),
                                completeness=1 + round(4 * auto["claim_coverage"]),
                                relevance=5 - round(4 * auto["seductive_detail_rate"]), learner_model_fit=1 + round(4 * rd))
                    if role == "judge_learner":
                        base["likeability"] = 4
                    return RubricScores(**base, confidence=0.5)
                r = await self.llm.json(
                    "judge", persona,
                    f"LEARNER: {it['learner']}\nVERIFIED CLAIMS:\n{claims_txt}\n\nSTORY:\n\"\"\"\n{it['text']}\n\"\"\"\n{RUBRIC_GUIDE}",
                    RubricScores, fb, max_tokens=260, temperature=0.2, seed=seed)
                results[it["key"]]["judges"][role] = r.model_dump()
        for key, r in results.items():
            js = list(r["judges"].values())
            r["dims"] = {d: round(statistics.mean(j[d] for j in js), 2) for d in RUBRIC_DIMENSIONS}
            r["disagreement"] = {d: round(statistics.pstdev([j[d] for j in js]), 2) for d in RUBRIC_DIMENSIONS}
            r["mean_disagreement"] = round(statistics.mean(r["disagreement"].values()), 3)
            r["needs_human_review"] = r["mean_disagreement"] > 1.0 or any(v >= 2 for v in r["disagreement"].values())
        return results

    async def pairwise(self, a: dict, b: dict, criterion: str) -> dict:
        """Compare two stories in both orders; inconsistent outcomes are reported as position bias."""
        async def ask(x: dict, y: dict) -> str:
            r = await self.llm.json(
                "judge", "You are an independent evaluator.",
                f"Criterion: {criterion}\n\nA:\n\"\"\"\n{x['text'][:2000]}\n\"\"\"\n\nB:\n\"\"\"\n{y['text'][:2000]}\n\"\"\"\nWhich is better? A, B or tie. Give a reason of at most 15 words.",
                PairwiseChoice, lambda: PairwiseChoice(better="tie", reason="fallback"), max_tokens=300, temperature=0.0)
            if r.reason == "fallback":
                return "no valid answer"  # never report a failed call as a tie
            return {"A": x["key"], "B": y["key"]}.get(r.better, "tie")
        first, second = await ask(a, b), await ask(b, a)
        return {"pair": [a["key"], b["key"]], "first": first, "reversed": second, "consistent": first == second and first != "no valid answer"}


async def run_counterfactual(rt, topic: str, profiles: list[str] | None = None, audio: bool = False,
                             profile: str = "fast", log=print) -> dict:
    """Same concept, same evidence, different learners."""
    profiles = profiles or list(COUNTERFACTUAL_PROFILES)
    t0 = time.time()
    # 1) fixed evidence: ground once so that the factual content is held constant across learners
    base_id = "cf_grounding"
    rt.learner.create_learner(base_id, {"name": "CF grounding", "age": 16, "reading_grade": 10})
    log(f"[eval] grounding '{topic}' once for all profiles …")
    snap = rt.learner.snapshot(base_id, topic)
    plan = await rt.council.plan({"session_id": None, "topic": topic, "learner": snap,
                                  "learner_summary": rt.learner.summary_text(snap),
                                  "delivery": rt.learner.delivery_profile(snap), "cfg": rt.settings.profile_cfg(profile),
                                  "form_ranking": rt.learner.rank_forms(base_id, snap, topic, False), "sensitive": None})
    evidence = plan["evidence"]
    claims = evidence["claims"]
    runs = {}
    for name in profiles:
        p = dict(COUNTERFACTUAL_PROFILES[name])
        lid = f"cf_{name}_{int(t0)}"
        rt.learner.create_learner(lid, {k: v for k, v in p.items() if not k.startswith("_")})
        if p.get("_mastery") is not None:
            node = rt.graphs.ensure_concept(lid, slugify(topic), topic)
            node["mastery"] = p["_mastery"]
            node["observations"] = 3
            if p.get("_misconception") and plan["brief"]["misconceptions"]:
                node["misconceptions"] = [{"text": plan["brief"]["misconceptions"][0], "strength": 0.7}]
            rt.graphs.save_learner(lid)
        log(f"[eval] generating for profile {name} …")
        res = await rt.orchestrator.run_blocking(learner_id=lid, topic=topic, profile=profile, render_audio=audio,
                                                 evidence_override=evidence)
        runs[name] = res
    # 2) per-profile measurements
    core = sorted(claims, key=lambda c: -c["best_support"])[:3]
    rows = {}
    for name, res in runs.items():
        if res.get("status") != "complete":
            rows[name] = {"status": res.get("status"), "error": res.get("error")}
            continue
        st = res["selected_story"]
        rd = readability(st["text"])
        p = COUNTERFACTUAL_PROFILES[name]
        interests = p["interests"]
        analogy_text = (st["text"] + " " + " ".join(st.get("analogy_mappings", []))).lower()
        script = res.get("selected_script") or {}
        items = res.get("assessment") or []
        rows[name] = {
            "status": "complete", "reading_grade_target": p["reading_grade"], "story_fk_grade": rd["fk_grade"],
            "avg_word_len": rd["avg_word_len"], "polysyllable_ratio": rd["polysyllable_ratio"], "words": rd["words"],
            "explanation_depth": res["brief"]["explanation_depth"], "narrative_form": st["spec"]["form"],
            "strategy": res["brief"]["strategy"], "analogy_domain": res["brief"]["analogy_domain"],
            "analogy_uses_interest": any(any(w in analogy_text for w in term_set(i)) for i in interests),
            "speaking_rate": res["delivery"]["speaking_rate"], "pause_scale": res["delivery"]["pause_scale"],
            "segment_max_turns": res["delivery"]["segment_max_turns"],
            "script_turns": sum(len(sg["turns"]) for sg in script.get("segments", [])),
            "assessment_types": [i["type"] for i in items],
            "assessment_mean_stem_words": round(statistics.mean(len(i["stem"].split()) for i in items), 1) if items else None,
            "claim_ids_used": st["claim_ids_used"],
            "core_claim_coverage": round(sum(1 for c in core if support(c["text"], st["text"]) >= 0.5 or c["id"] in st["claim_ids_used"]) / max(1, len(core)), 3),
            "story_audit": res["metrics"]["story_audit"], "metrics": {k: res["metrics"][k] for k in (
                "latency_s", "llm_calls", "output_tokens", "fallbacks", "story_regenerations", "council_disagreement",
                "judge_disagreement", "human_review_escalations")},
            "podcast": {**(res["metrics"].get("podcast") or {}), **_asr(rt, res)} if audio else None,
            "session_id": res["session_id"],
            "learner": res["learner_summary"],
            "text": st["text"],
        }
    ok = {k: v for k, v in rows.items() if v.get("status") == "complete"}
    # 3) adaptation checks: controlled changes in learner state -> appropriate changes in output
    names = list(ok)
    adaptation = {
        "fk_grade_tracks_reading_level_spearman": _spearman([ok[n]["reading_grade_target"] for n in names],
                                                            [ok[n]["story_fk_grade"] for n in names]),
        "novice_slower_than_expert": (ok["young_novice"]["speaking_rate"] < ok["adult_expert"]["speaking_rate"])
        if {"young_novice", "adult_expert"} <= set(ok) else None,
        "accessibility_slowest_rate": (ok["accessibility"]["speaking_rate"] == min(r["speaking_rate"] for r in ok.values()))
        if "accessibility" in ok else None,
        "depth_by_profile": {n: ok[n]["explanation_depth"] for n in names},
        "analogy_matches_interests_rate": round(sum(ok[n]["analogy_uses_interest"] for n in names) / max(1, len(names)), 3),
        "factual_stability": {
            "core_claim_coverage_mean": round(statistics.mean(ok[n]["core_claim_coverage"] for n in names), 3) if names else None,
            "claim_set_jaccard_mean": round(statistics.mean(
                len(set(ok[a]["claim_ids_used"]) & set(ok[b]["claim_ids_used"])) / max(1, len(set(ok[a]["claim_ids_used"]) | set(ok[b]["claim_ids_used"])))
                for i, a in enumerate(names) for b in names[i + 1:]), 3) if len(names) > 1 else None,
            "unsupported_rate_mean": round(statistics.mean(ok[n]["story_audit"]["unsupported_rate"] for n in names), 3) if names else None,
        },
    }
    # 4) rubric evaluation with >= 2 independent judges + reversed pairwise on one pair
    rub = RubricEvaluator(rt.llm)
    items = []
    for n in names:
        a = ok[n]["story_audit"]
        target = ok[n]["reading_grade_target"]
        a = {**a, "readability_fit": max(0.0, 1 - abs(ok[n]["story_fk_grade"] - target) / 6)}
        items.append({"key": n, "text": ok[n]["text"], "learner": ok[n]["learner"], "auto": a})
    log("[eval] rubric scoring with 2 independent judges …")
    rubric = await rub.score(items, claims) if items else {}
    pair = await rub.pairwise(items[0], items[1], "accuracy and clarity of the core explanation, ignoring audience") if len(items) > 1 else None
    report = {
        "topic": topic, "profile": profile, "created_at": time.time(), "duration_s": round(time.time() - t0, 1),
        "llm_backend": rt.llm.backend,
        "evidence": {"metrics": evidence["metrics"], "claims": claims, "rejected_claims": evidence.get("rejected_claims", []),
                     "sources": sorted({p["title"] for p in evidence["passages"]})},
        "profiles": {n: {k: v for k, v in r.items() if k not in ("text",)} for n, r in rows.items()},
        "stories": {n: ok[n]["text"] for n in names},
        "adaptation": adaptation,
        "rubric": rubric,
        "pairwise_reversed": pair,
        "system": {
            "mean_latency_s": round(statistics.mean(ok[n]["metrics"]["latency_s"] for n in names), 2) if names else None,
            "mean_llm_calls": round(statistics.mean(ok[n]["metrics"]["llm_calls"] for n in names), 1) if names else None,
            "regeneration_rate": round(sum(ok[n]["metrics"]["story_regenerations"] > 0 for n in names) / max(1, len(names)), 3),
            "escalation_rate": round(sum(ok[n]["metrics"]["human_review_escalations"] > 0 for n in names) / max(1, len(names)), 3),
            "mean_council_disagreement": round(statistics.mean(ok[n]["metrics"]["council_disagreement"] or 0 for n in names), 3) if names else None,
            "fallback_calls": sum(ok[n]["metrics"]["fallbacks"] for n in names),
        },
        "human_review_packet": [
            {"profile": n, "learner": ok[n]["learner"], "question": "Is this adaptation appropriate for this learner, and is "
             "the core explanation the same as for the other profiles?", "session_id": ok[n]["session_id"]} for n in names],
    }
    return report


def to_markdown(r: dict) -> str:
    L = [f"# PODSAGE component evaluation — {r['topic']}", "",
         f"Backend: `{r['llm_backend']}` · profile `{r['profile']}` · {r['duration_s']} s", "",
         "## Evidence & factuality", "", "| metric | value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in r["evidence"]["metrics"].items()]
    L += ["", f"Sources: {', '.join(r['evidence']['sources'])}", "", "## Adaptation (counterfactual profiles)", "",
          "| profile | target grade | story FK | words | depth | form | analogy→interest | rate | pause× | core claims | unsupported |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, p in r["profiles"].items():
        if p.get("status") != "complete":
            L.append(f"| {n} | — | error: {p.get('error')} |")
            continue
        L.append(f"| {n} | {p['reading_grade_target']} | {p['story_fk_grade']} | {p['words']} | {p['explanation_depth']} | "
                 f"{p['narrative_form']} | {p['analogy_uses_interest']} | {p['speaking_rate']} | {p['pause_scale']} | "
                 f"{p['core_claim_coverage']} | {p['story_audit']['unsupported_rate']} |")
    L += ["", "```json", json.dumps(r["adaptation"], indent=2), "```", "", "## Rubric (2 independent judges, randomised order)", ""]
    if r["rubric"]:
        dims = list(next(iter(r["rubric"].values()))["dims"])
        L += ["| dimension | " + " | ".join(r["rubric"]) + " |", "|---|" + "---|" * len(r["rubric"])]
        for d in dims:
            L.append(f"| {d} | " + " | ".join(f"{v['dims'][d]} (±{v['disagreement'][d]})" for v in r["rubric"].values()) + " |")
        L.append("| **needs human review** | " + " | ".join(str(v["needs_human_review"]) for v in r["rubric"].values()) + " |")
    if r.get("pairwise_reversed"):
        p = r["pairwise_reversed"]
        L += ["", f"Pairwise {p['pair']}: first order → {p['first']}, reversed → {p['reversed']} "
                  f"({'consistent' if p['consistent'] else 'position bias detected'})."]
    L += ["", "## Podcast rendering (automatic)", ""]
    for n, p in r["profiles"].items():
        if p.get("podcast"):
            L.append(f"- **{n}**: {json.dumps(p['podcast'])}")
    L += ["", "## System performance", "", "```json", json.dumps(r["system"], indent=2), "```", "",
          "LLM-judge scores are formative signals, not measures of human learning; the human review packet lists "
          "the items reviewers should rate."]
    return "\n".join(L)


def save_report(rt, report: dict) -> dict:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = rt.settings.eval_dir / f"eval_{slugify(report['topic'])}_{stamp}"
    Path(f"{base}.json").write_text(json.dumps(report, indent=2, default=str))
    Path(f"{base}.md").write_text(to_markdown(report))
    return {"json": f"{base}.json", "markdown": f"{base}.md"}


def human_rating_summary(rt) -> dict:
    """Aggregate human MOS / rubric ratings and correlate them with LLM-judge composites."""
    rows = rt.db.query("SELECT session_id,target,ratings_json FROM human_ratings")
    mos: dict[str, list[float]] = {"naturalness": [], "intelligibility": []}
    pairs = []
    for r in rows:
        d = json.loads(r["ratings_json"])
        for k in mos:
            if k in d:
                mos[k].append(float(d[k]))
        if r["target"] == "story" and "overall" in d:
            s = rt.orchestrator.get(r["session_id"]) or {}
            sj = s.get("story_judging") or {}
            w = (sj.get("decision") or {}).get("winner")
            if w:
                pairs.append((float(d["overall"]), sj["scores"][w]["composite"]))
    return {"n_ratings": len(rows),
            "podcast_mos": {k: round(statistics.mean(v), 2) if v else None for k, v in mos.items()},
            "llm_vs_human_spearman": _spearman([p[0] for p in pairs], [p[1] for p in pairs]), "n_story_pairs": len(pairs)}


async def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="photosynthesis")
    ap.add_argument("--profiles", default="all")
    ap.add_argument("--profile", default="fast")
    ap.add_argument("--audio", action="store_true")
    a = ap.parse_args()
    from ..runtime import Runtime

    rt = Runtime()
    info = await rt.startup(warm=False)
    print("[eval] backend:", info)
    profs = None if a.profiles == "all" else a.profiles.split(",")
    rep = await run_counterfactual(rt, a.topic, profs, a.audio, a.profile)
    paths = save_report(rt, rep)
    print(to_markdown(rep))
    print("\nSaved:", paths)
    await rt.shutdown()


if __name__ == "__main__":
    asyncio.run(_main())
