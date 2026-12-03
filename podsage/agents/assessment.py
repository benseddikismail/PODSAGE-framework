"""Assessment, Memory and Gamification Agent.

Instructions come from the Evidence Council's brief. Generates diagnostic
prequestions, misconception probes, comprehension checks, self-explanation
prompts, transfer and delayed-retrieval questions, each paired with a
confidence judgment. Corrective feedback follows every unsuccessful attempt.
Points reward retrieval, explanation, revision and source evaluation — never
passive listening. Competitive features switch off when they appear to
undermine motivation.
"""
from __future__ import annotations

import logging
import random
import re
import time

from ..llm import LLM
from ..schemas import AnswerKeyCheck, AssessmentItemOut, AssessmentSet, OpenGrade, SolvedItem
from ..storage.db import DB
from ..textutils import content_terms, slugify, support, words

log = logging.getLogger("podsage.assessment")

POINTS = {
    "retrieval_correct": 10,
    "retrieval_attempt": 3,
    "self_explanation": 15,
    "revision": 8,
    "misconception_fixed": 12,
    "source_evaluation": 5,
    "studio_creation": 25,
    "review_on_time": 10,
}
BADGES = {
    "first_retrieval": ("First Retrieval", "Answered your first retrieval question correctly"),
    "myth_buster": ("Myth Buster", "Corrected a misconception you once held"),
    "source_sleuth": ("Source Sleuth", "Evaluated 5 sources or claims"),
    "teacher": ("Teacher", "Created your own explanation in PODSAGE Studio"),
    "spacing_streak": ("Spacing Streak", "Completed 3 spaced reviews"),
    "explainer": ("Explainer", "3 strong self-explanations"),
    "comeback": ("Comeback", "Got a question right after revising a wrong answer"),
}
MILESTONES = [3, 5, 10, 20]


class AssessmentAgent:
    def __init__(self, llm: LLM):
        self.llm = llm

    # ---------------------------------------------------------------- generation
    async def prequestions(self, brief: dict, claims: list[dict], learner_summary: str, n: int = 2) -> list[dict]:
        user = (
            f"TOPIC: {brief['topic']}\nLEARNER: {learner_summary}\nVERIFIED CLAIMS:\n"
            + "\n".join(f"[{c['id']}] {c['text']}" for c in claims)
            + f"\nMISCONCEPTIONS: {'; '.join(brief['misconceptions']) or 'none'}\n"
            f"Write {n} diagnostic prequestions (type prequestion, multiple choice with exactly 4 options) that the "
            "learner attempts BEFORE the lesson to direct attention to its key ideas. In at least one question one "
            "wrong option should express a listed misconception (give its index in misconception_option, else -1). "
            "feedback: 1-2 sentences explaining the correct answer. key_points: empty."
        )
        out = await self.llm.json("assessment", self._system(), user, AssessmentSet,
                                  lambda: self._fallback(brief, claims, ["prequestion"] * n, seed=1),
                                  max_tokens=260 * n + 150, temperature=0.4)
        items = await self._keep_sound(out.items[:n], claims) or self._fallback(brief, claims, ["prequestion"], seed=1).items
        return self._finalize(items, brief, claims, "pre")

    async def post_assessment(self, brief: dict, claims: list[dict], story: dict, learner_summary: str,
                              review: bool = False) -> list[dict]:
        depth = brief["explanation_depth"]
        level = {"intro": "recall and understanding, simple wording",
                 "intermediate": "understanding and application",
                 "advanced": "application, analysis and far transfer"}[depth]
        if review:
            types = ["delayed_retrieval", "delayed_retrieval", "transfer"]
            ask = ("Write 2 delayed_retrieval questions (multiple choice, 4 options) that require recalling the core "
                   "ideas without hints, and 1 transfer question applying them to a new situation.")
        else:
            types = ["misconception_probe", "comprehension", "comprehension", "self_explanation", "transfer"]
            ask = ("Write exactly 5 items in this order: 1 misconception_probe (multiple choice; one option is the "
                   "misconception, set misconception_option), 2 comprehension checks (multiple choice), 1 "
                   "self_explanation prompt (open response: options empty, correct_index -1, 2-3 key_points written as short "
                   "plain statements without labels), "
                   "1 transfer question (multiple choice) applying the idea to an unfamiliar situation.")
        user = (
            f"TOPIC: {brief['topic']}\nLEARNER: {learner_summary}\nDIFFICULTY: {level}\n"
            f"OBJECTIVES: {'; '.join(brief['learning_objectives'])}\nMISCONCEPTIONS: {'; '.join(brief['misconceptions']) or 'none'}\n"
            "VERIFIED CLAIMS:\n" + "\n".join(f"[{c['id']}] {c['text']}" for c in claims)
            + f"\nSTORY THE LEARNER JUST HEARD (title: {story['title']}):\n\"\"\"\n{story['text'][:2200]}\n\"\"\"\n"
            f"{ask} Multiple-choice items have exactly 4 options. Every item's feedback is a corrective explanation "
            "grounded in the claims."
        )
        out = await self.llm.json("assessment", self._system(), user, AssessmentSet,
                                  lambda: self._fallback(brief, claims, types, seed=2),
                                  max_tokens=1500, temperature=0.4)
        items = out.items
        if len(items) < len(types) - 1:
            items = self._fallback(brief, claims, types, seed=2).items
        items = await self._keep_sound(items[: len(types) + 1], claims)
        if len(items) < 2:
            items += self._fallback(brief, claims, types[:2], seed=2).items
        return self._finalize(items, brief, claims, "rev" if review else "post")

    @staticmethod
    def _system() -> str:
        return ("You are PODSAGE's Assessment Agent. You write accurate, unambiguous questions grounded only in the "
                "verified claims, following the Evidence Council's instructions.")

    async def _keep_sound(self, items: list[AssessmentItemOut], claims: list[dict]) -> list[AssessmentItemOut]:
        """Independent answer-key check: a solver answers each question from the claims without seeing the key.
        Questions with a wrong key, or with more than one right answer, are dropped."""
        mcq = [(i, it) for i, it in enumerate(items) if it.options and 0 <= it.correct_index < len(it.options)]
        if not mcq:
            return items
        listing = "\n\n".join(f"QUESTION {i}: {it.stem}\n" + "\n".join(f"  {j}: {o}" for j, o in enumerate(it.options)) for i, it in mcq)
        out = await self.llm.json(
            "judge", "You answer multiple-choice questions carefully, using the given facts.",
            "FACTS:\n" + "\n".join(f"- {c['text']}" for c in claims) + f"\n\n{listing}\n\nFor each question list the index of every option "
            "that correctly answers THAT question. Usually there is exactly one. A true statement that does not answer the question is not correct.",
            AnswerKeyCheck, lambda: AnswerKeyCheck(solved=[SolvedItem(question=i, correct_options=[it.correct_index]) for i, it in mcq]),
            max_tokens=60 * len(mcq) + 80, temperature=0.0)
        solved = {s.question: set(s.correct_options) for s in out.solved}
        bad = {i for i, it in mcq if i in solved and solved[i] != {it.correct_index}}
        if bad:
            log.info("answer-key check dropped %d of %d questions", len(bad), len(mcq))
        return [it for i, it in enumerate(items) if i not in bad]

    def _finalize(self, items: list[AssessmentItemOut], brief: dict, claims: list[dict], prefix: str) -> list[dict]:
        concept = slugify(brief["topic"])
        out = []
        for i, it in enumerate(items):
            d = it.model_dump()
            is_open = d["type"] == "self_explanation" or not d["options"]
            if is_open:
                d["options"], d["correct_index"], d["misconception_option"] = [], -1, -1
                if not d["key_points"]:
                    d["key_points"] = [c["text"] for c in claims[:2]]
            else:
                d["options"] = [re.sub(r"^\s*(?:[A-Da-d]|[1-4])\s*[.):]\s+", "", o) for o in d["options"][:4]]
                if not (0 <= d["correct_index"] < len(d["options"])):
                    d["correct_index"] = 0
                if not (0 <= d["misconception_option"] < len(d["options"])) or d["misconception_option"] == d["correct_index"]:
                    d["misconception_option"] = -1
            # attach the best-supporting citation for corrective feedback
            text = d["stem"] + " " + (d["options"][d["correct_index"]] if not is_open else " ".join(d["key_points"]))
            best = max(claims, key=lambda c: support(c["text"], text), default=None)
            d["citation"] = best["citation"] if best else None
            d["claim_id"] = best["id"] if best else None
            d["misconception_text"] = (d["options"][d["misconception_option"]] if d["misconception_option"] >= 0 else
                                       (brief["misconceptions"][0] if d["type"] == "misconception_probe" and brief["misconceptions"] else None))
            d.update(id=f"{prefix}{i + 1}", concept=concept, concept_label=brief["topic"], format="open" if is_open else "mcq")
            out.append(d)
        return out

    @staticmethod
    def _fallback(brief: dict, claims: list[dict], types: list[str], seed: int = 0) -> AssessmentSet:
        """Cloze-style items generated from verified claims (no model needed)."""
        rng = random.Random(seed)
        terms = [t for t in brief.get("key_terms", []) if t]
        vocab = list(dict.fromkeys(terms + [w for c in claims for w in words(c["text"]) if len(w) > 6]))
        items = []
        for i, typ in enumerate(types):
            c = claims[i % len(claims)] if claims else {"text": f"{brief['topic']} is an important idea."}
            if typ == "self_explanation":
                items.append(AssessmentItemOut(
                    type="self_explanation", stem=f"In your own words, explain how {brief['topic']} works and why.",
                    options=[], correct_index=-1, misconception_option=-1,
                    feedback="A strong answer names the key steps and links them with because/so.",
                    key_points=[cl["text"] for cl in claims[:3]]))
                continue
            cw = [w for w in words(c["text"]) if len(w) > 5 and w in [v.lower() for v in vocab]] or \
                 [w for w in words(c["text"]) if len(w) > 5] or ["it"]
            answer = cw[0]
            stem = re.sub(rf"\b{re.escape(answer)}\b", "_____", c["text"], count=1, flags=re.I)
            distract = [v for v in vocab if v.lower() != answer and v.lower() not in c["text"].lower()]
            rng.shuffle(distract)
            opts = [answer] + (distract + ["energy", "pressure", "temperature"])[:3]
            rng.shuffle(opts)
            mis_idx = -1
            if typ == "misconception_probe" and brief.get("misconceptions"):
                stem = f"Which statement about {brief['topic']} is accurate?"
                opts = [c["text"], brief["misconceptions"][0], f"{brief['topic'].capitalize()} has nothing to do with {cw[-1]}.",
                        "None of these statements is accurate."]
                rng.shuffle(opts)
                mis_idx = opts.index(brief["misconceptions"][0])
                answer = c["text"]
            if typ == "transfer":
                stem = f"Transfer: in a new situation, which idea from {brief['topic']} would you use? Complete: {stem}"
            items.append(AssessmentItemOut(
                type=typ, stem=f"Fill in the blank: {stem}" if typ not in ("misconception_probe", "transfer") else stem,
                options=opts, correct_index=opts.index(answer), misconception_option=mis_idx,
                feedback=f"The evidence says: {c['text']}", key_points=[]))  # type: ignore[arg-type]
        return AssessmentSet(items=items)

    # ---------------------------------------------------------------- grading
    async def grade(self, item: dict, response: str | int, learner_summary: str) -> dict:
        if item["format"] == "mcq":
            idx = int(response)
            correct = idx == item["correct_index"]
            picked_mis = idx == item["misconception_option"] and item["misconception_option"] >= 0
            return {"score": 1.0 if correct else 0.0, "correct": correct,
                    "misconception": item.get("misconception_text") if picked_mis else None,
                    "feedback": self._mcq_feedback(item, idx, correct, picked_mis)}
        text = str(response or "").strip()

        def fb() -> OpenGrade:
            cov = [kp for kp in item["key_points"] if support(kp, text, check_numbers=False) >= 0.4]
            miss = [kp for kp in item["key_points"] if kp not in cov]
            score = len(cov) / max(1, len(item["key_points"]))
            if len(content_terms(text)) < 5:
                score = min(score, 0.2)
            return OpenGrade(score=round(score, 2), covered=cov, missing=miss, misconception_detected="",
                             feedback="Good — you covered the key ideas." if score >= 0.7 else
                             "Add the missing ideas and connect them with 'because' or 'so'.")
        g = await self.llm.json(
            "assessment", "You grade a learner's self-explanation against rubric key points. Be fair and encouraging, "
            "and give specific corrective feedback.",
            f"LEARNER: {learner_summary}\nPROMPT: {item['stem']}\nRUBRIC KEY POINTS:\n- " + "\n- ".join(item["key_points"])
            + f"\nLEARNER ANSWER:\n\"\"\"\n{text[:1500]}\n\"\"\"\nScore 0-1 for coverage and correctness. covered and "
            "missing: short labels (under 8 words each). misconception_detected: empty unless clearly present. "
            "feedback: 1-2 encouraging, specific sentences.",
            OpenGrade, fb, max_tokens=600, temperature=0.1)
        return {"score": g.score, "correct": g.score >= 0.6, "misconception": g.misconception_detected or None,
                "feedback": g.feedback, "covered": g.covered, "missing": g.missing}

    @staticmethod
    def _mcq_feedback(item: dict, idx: int, correct: bool, picked_mis: bool) -> str:
        cite = item.get("citation") or {}
        src = f" (Source: {cite.get('title')})" if cite.get("title") else ""
        if correct:
            return f"Correct! {item['feedback']}"
        right = item["options"][item["correct_index"]]
        if picked_mis:
            return (f"This is a common misconception. The accepted explanation: \"{right}\". {item['feedback']}{src}")
        return f"Not quite. The answer is \"{right}\". {item['feedback']}{src}"


class Gamification:
    def __init__(self, db: DB):
        self.db = db

    def award(self, learner_id: str, kind: str, reason: str, multiplier: float = 1.0) -> int:
        amount = int(round(POINTS[kind] * multiplier))
        if amount > 0:
            self.db.execute("INSERT INTO points(learner_id,kind,amount,reason,ts) VALUES(?,?,?,?,?)",
                            (learner_id, kind, amount, reason, time.time()))
        return amount

    def _badge(self, learner_id: str, badge: str) -> dict | None:
        if self.db.one("SELECT 1 FROM badges WHERE learner_id=? AND badge=?", (learner_id, badge)):
            return None
        self.db.execute("INSERT INTO badges(learner_id,badge,ts) VALUES(?,?,?)", (learner_id, badge, time.time()))
        name, desc = BADGES[badge]
        return {"id": badge, "name": name, "description": desc}

    def check_badges(self, learner_id: str, mastered: int) -> list[dict]:
        counts = {r["kind"]: r["n"] for r in self.db.query(
            "SELECT kind, COUNT(*) n FROM points WHERE learner_id=? GROUP BY kind", (learner_id,))}
        strong_se = self.db.one("SELECT COUNT(*) n FROM answers WHERE learner_id=? AND item_type='self_explanation' AND score>=0.7",
                                (learner_id,))["n"]
        new = []
        rules = [
            ("first_retrieval", counts.get("retrieval_correct", 0) >= 1),
            ("myth_buster", counts.get("misconception_fixed", 0) >= 1),
            ("source_sleuth", counts.get("source_evaluation", 0) >= 5),
            ("teacher", counts.get("studio_creation", 0) >= 1),
            ("spacing_streak", counts.get("review_on_time", 0) >= 3),
            ("explainer", strong_se >= 3),
            ("comeback", counts.get("revision", 0) >= 1),
        ]
        for b, ok in rules:
            if ok and (got := self._badge(learner_id, b)):
                new.append(got)
        for m in MILESTONES:
            if mastered >= m and (got := self._milestone(learner_id, m)):
                new.append(got)
        return new

    def _milestone(self, learner_id: str, m: int) -> dict | None:
        bid = f"milestone_{m}"
        if self.db.one("SELECT 1 FROM badges WHERE learner_id=? AND badge=?", (learner_id, bid)):
            return None
        self.db.execute("INSERT INTO badges(learner_id,badge,ts) VALUES(?,?,?)", (learner_id, bid, time.time()))
        return {"id": bid, "name": f"{m} Concepts Mastered", "description": f"Reached mastery on {m} concepts"}

    def summary(self, learner_id: str, competitive: bool, mastery: dict[str, float]) -> dict:
        total = self.db.one("SELECT COALESCE(SUM(amount),0) s FROM points WHERE learner_id=?", (learner_id,))["s"]
        by_kind = self.db.query("SELECT kind, SUM(amount) s FROM points WHERE learner_id=? GROUP BY kind", (learner_id,))
        badges = [{"id": r["badge"], "name": BADGES.get(r["badge"], (r["badge"].replace("_", " ").title(), ""))[0]}
                  for r in self.db.query("SELECT badge FROM badges WHERE learner_id=? ORDER BY ts", (learner_id,))]
        unlocked = [c for c, m in mastery.items() if m >= 0.8]
        consent = self.db.get_consent(learner_id)
        out = {"points": total, "by_kind": {r["kind"]: r["s"] for r in by_kind}, "badges": badges,
               "unlocked_deep_dives": unlocked,
               "challenges": [{"id": "explain", "text": "Explain a topic in Studio so a friend could understand it", "reward": POINTS["studio_creation"]},
                              {"id": "sources", "text": "Check 5 claims against their sources", "reward": POINTS["source_evaluation"] * 5}],
               "competitive_enabled": bool(consent["leaderboard"]) and competitive}
        if out["competitive_enabled"]:
            out["leaderboard"] = self.leaderboard()
        return out

    def leaderboard(self) -> list[dict]:
        week = time.time() - 7 * 86400
        return self.db.query(
            "SELECT l.name, SUM(p.amount) points FROM points p JOIN learners l ON l.id=p.learner_id "
            "JOIN consent c ON c.learner_id=p.learner_id WHERE c.leaderboard=1 AND p.ts>? "
            "GROUP BY p.learner_id ORDER BY points DESC LIMIT 10", (week,))

    def motivation_check(self, learner_id: str, state: dict) -> str | None:
        """Disable competitive features when they appear to undermine motivation:
        falling engagement while ranked in the bottom half of an opted-in leaderboard."""
        if not state.get("competitive", True) or not self.db.get_consent(learner_id)["leaderboard"]:
            return None
        board = self.leaderboard()
        names = [r["name"] for r in board]
        me = self.db.get_learner(learner_id)["name"]
        bottom_half = me in names and names.index(me) >= len(names) / 2 and len(names) >= 2
        recent = self.db.query("SELECT score FROM answers WHERE learner_id=? ORDER BY ts DESC LIMIT 6", (learner_id,))
        acc_dropping = len(recent) >= 6 and sum(r["score"] for r in recent[:3]) < sum(r["score"] for r in recent[3:])
        if bottom_half and (state.get("engagement", 1) < 0.5 or acc_dropping):
            state["competitive"] = False
            return "Leaderboard hidden — switched to personal-best mode to keep the focus on your own progress."
        return None
