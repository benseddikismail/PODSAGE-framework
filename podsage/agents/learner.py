"""Learner-State and Adaptive Learning Agent.

Maintains s_{u,t} = [k, f, c, e, p, x]:
  k  knowledge & misconceptions  -> Bayesian Knowledge Tracing per concept node
  f  memory strength & forgetting -> half-life model, R = 2^(-dt/h)
  c  confidence & cognitive effort -> calibration (Brier/bias) + latency EMA
  e  engagement                    -> EMA over behavioural signals
  p  interests & presentation prefs (never fixed VAK "learning styles")
  x  context & accessibility requirements

Behavioural signals update *probabilistic* confusion estimates (log-odds with a
per-signal cap so that no single behaviour is definitive). When uncertainty
stays high the agent asks a clarifying question instead of guessing.

The adaptive policy combines evidence-based rules with a LinUCB contextual
bandit over narrative forms.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ..schemas import NARRATIVE_FORMS, SAFE_FORMS_SENSITIVE
from ..storage.db import DB
from ..storage.graphstore import GraphStore
from ..textutils import slugify, term_set

DAY = 86400.0

# BKT parameters
P_TRANSIT = 0.15
P_SLIP = 0.10
P_GUESS = {"mcq": 0.25, "open": 0.10}

# Likelihood ratios for "this learner is confused about the concept"
SIGNAL_LR = {
    "replay": 1.6,
    "seek_back": 1.4,
    "long_pause": 1.25,
    "clarification_request": 3.0,
    "repeated_search": 1.8,
    "skip_forward": 0.85,
    "wrong_answer": 2.2,
    "correct_answer": 0.45,
    "low_confidence": 1.4,
    "slow_response": 1.3,
    "got_it": 0.3,
    "audio_complete": 0.9,
}
MAX_SINGLE_UPDATE = 0.9  # |delta log-odds| cap: no single behaviour is definitive
ENGAGEMENT_SIGNAL = {
    "audio_complete": 1.0, "quiz_submitted": 0.9, "story_read": 0.8, "replay": 0.7, "seek_back": 0.65,
    "long_pause": 0.5, "skip_forward": 0.3, "abandon": 0.0, "source_opened": 0.85,
}

FEATURES = ["bias", "mastery", "age", "engagement", "confidence", "interest", "sensitive", "challenge"]
D = len(FEATURES)
LINUCB_ALPHA = 0.6


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


DEFAULT_PROFILE = {
    "name": "Learner",
    "age": 16,
    "reading_grade": 9,
    "language": "en",
    "interests": [],
    "accessibility": [],  # slower_speech, transcript, dyslexia_friendly, hearing_impaired, reduced_motion
    "time_budget_min": 10,
    "desired_challenge": "balanced",  # gentle | balanced | stretch
    "prefs": {"podcast_speed": 1.0, "humor": True},
}


class LearnerStateAgent:
    def __init__(self, db: DB, graphs: GraphStore):
        self.db = db
        self.graphs = graphs

    # ------------------------------------------------------------- profile/state
    def create_learner(self, learner_id: str, profile: dict, consent: dict | None = None) -> dict:
        prof = {**DEFAULT_PROFILE, **profile}
        prof["prefs"] = {**DEFAULT_PROFILE["prefs"], **profile.get("prefs", {})}
        self.db.upsert_learner(learner_id, prof.get("name", learner_id), prof)
        self.db.set_consent(learner_id, **(consent or {}))
        if not self.db.get_state(learner_id):
            self.db.put_state(learner_id, self._initial_state(prof))
        self.graphs.learner(learner_id)
        self.graphs.save_learner(learner_id)
        return prof

    @staticmethod
    def _initial_state(profile: dict) -> dict:
        interests = {slugify(i): 1.0 for i in profile.get("interests", [])}
        return {
            "calibration": {"n": 0, "brier": 0.0, "bias": 0.0},
            "effort": {"ms_per_word_ema": None, "high_effort": False},
            "engagement": 0.7,
            "interests": interests,
            "form_affinity": {},
            "bandit": {f: {"A": np.eye(D).tolist(), "b": [0.0] * D} for f in NARRATIVE_FORMS},
            "clock_offset_days": 0.0,
            "competitive": True,
            "recent_topics": [],
            "pending_clarification": None,
        }

    def profile(self, learner_id: str) -> dict:
        row = self.db.get_learner(learner_id)
        if not row:
            raise KeyError(learner_id)
        return row["profile"]

    def state(self, learner_id: str) -> dict:
        st = self.db.get_state(learner_id)
        if not st:
            st = self._initial_state(self.profile(learner_id))
            self.db.put_state(learner_id, st)
        return st

    def now(self, learner_id: str) -> float:
        """Learner clock (supports simulated time travel for demos of spacing)."""
        return time.time() + self.state(learner_id).get("clock_offset_days", 0.0) * DAY

    def advance_clock(self, learner_id: str, days: float) -> float:
        st = self.state(learner_id)
        st["clock_offset_days"] = st.get("clock_offset_days", 0.0) + days
        self.db.put_state(learner_id, st)
        return st["clock_offset_days"]

    # ------------------------------------------------------------- snapshot
    def retrievability(self, node: dict, t: float) -> float | None:
        if not node.get("last_review"):
            return None
        dt_days = max(0.0, (t - node["last_review"]) / DAY)
        return round(2 ** (-dt_days / max(0.05, node.get("half_life_days", 1.5))), 3)

    def snapshot(self, learner_id: str, topic: str | None = None) -> dict:
        prof = self.profile(learner_id)
        st = self.state(learner_id)
        g = self.graphs.learner(learner_id)
        t = self.now(learner_id)
        concepts = {}
        for nid, n in g.nodes(data=True):
            if n.get("kind") != "concept" or n.get("mastery") is None:
                continue
            concepts[nid] = {
                "label": n.get("label", nid),
                "mastery": round(n["mastery"], 3),
                "observations": n.get("observations", 0),
                "misconceptions": [m["text"] for m in n.get("misconceptions", []) if m.get("strength", 0) > 0.3],
                "retrievability": self.retrievability(n, t),
                "half_life_days": round(n.get("half_life_days", 1.5), 2),
                "next_review": n.get("next_review"),
                "confusion": round(_sigmoid(n.get("confusion_logit", -1.386)), 3),
            }
        focus = None
        if topic:
            cid = slugify(topic)
            focus = concepts.get(cid) or self._match_concept(concepts, topic)
        cal = st["calibration"]
        snap = {
            "learner_id": learner_id,
            "k": {"concepts": concepts, "focus": focus},
            "f": {cid: {"retrievability": c["retrievability"], "half_life_days": c["half_life_days"]}
                  for cid, c in concepts.items()},
            "c": {
                "mean_confidence_bias": round(cal["bias"], 3),
                "brier": round(cal["brier"], 3),
                "calibration_label": self._calibration_label(cal),
                "high_effort": st["effort"]["high_effort"],
                "ms_per_word": st["effort"]["ms_per_word_ema"],
            },
            "e": {"engagement": round(st["engagement"], 3)},
            "p": {
                "interests": [k.replace("-", " ") for k in sorted(st["interests"], key=lambda k: -st["interests"][k])[:6]],
                "interest_weights": st["interests"],
                "form_affinity": st.get("form_affinity", {}),
                "podcast_speed": prof["prefs"].get("podcast_speed", 1.0),
                "humor": prof["prefs"].get("humor", True),
            },
            "x": {
                "age": prof["age"],
                "reading_grade": prof["reading_grade"],
                "language": prof["language"],
                "accessibility": prof["accessibility"],
                "time_budget_min": prof["time_budget_min"],
                "desired_challenge": prof["desired_challenge"],
            },
            "name": prof.get("name", learner_id),
            "competitive": st.get("competitive", True),
            "now": t,
        }
        return snap

    @staticmethod
    def _match_concept(concepts: dict, topic: str) -> dict | None:
        ts = term_set(topic)
        best, score = None, 0.0
        for c in concepts.values():
            s = len(ts & term_set(c["label"])) / max(1, len(ts))
            if s > score:
                best, score = c, s
        return best if score >= 0.6 else None

    @staticmethod
    def _calibration_label(cal: dict) -> str:
        if cal["n"] < 3:
            return "unknown"
        if cal["bias"] > 0.15:
            return "overconfident"
        if cal["bias"] < -0.15:
            return "underconfident"
        return "well-calibrated"

    def summary_text(self, snap: dict) -> str:
        x, k, c, p = snap["x"], snap["k"], snap["c"], snap["p"]
        focus = k.get("focus")
        if focus:
            prior = f"prior mastery of this topic {focus['mastery']:.2f} ({focus['observations']} observations)"
            if focus["misconceptions"]:
                prior += f"; known misconceptions: {'; '.join(focus['misconceptions'][:2])}"
        else:
            prior = "no prior evidence about this topic (treat as novice until prequestions say otherwise)"
        parts = [
            f"age {x['age']}, reading grade {x['reading_grade']}",
            prior,
            f"interests: {', '.join(p['interests']) or 'unknown'}",
            f"confidence calibration: {c['calibration_label']}",
            f"engagement {snap['e']['engagement']:.2f}",
            f"wants {x['desired_challenge']} challenge, ~{x['time_budget_min']} min",
        ]
        if x["accessibility"]:
            parts.append(f"accessibility needs: {', '.join(x['accessibility'])}")
        return "; ".join(parts)

    # ------------------------------------------------------------- adaptive policy
    def features(self, snap: dict, topic: str, sensitive: bool) -> np.ndarray:
        focus = snap["k"].get("focus") or {}
        interest = 0.0
        ts = term_set(topic)
        for k_, w in snap["p"]["interest_weights"].items():
            if ts & term_set(k_.replace("-", " ")):
                interest = max(interest, min(1.0, w))
        conf = 0.5 + snap["c"]["mean_confidence_bias"]
        challenge = {"gentle": 0.0, "balanced": 0.5, "stretch": 1.0}[snap["x"]["desired_challenge"]]
        return np.array([1.0, focus.get("mastery", 0.2), min(1.0, max(0.0, (snap["x"]["age"] - 6) / 14)),
                         snap["e"]["engagement"], conf, interest, float(sensitive), challenge])

    def allowed_forms(self, snap: dict, sensitive: bool) -> list[str]:
        """Evidence-based rules applied before the bandit."""
        forms = list(SAFE_FORMS_SENSITIVE) if sensitive else list(NARRATIVE_FORMS)
        if snap["x"]["age"] < 11 and not sensitive:
            forms = [f for f in forms if f != "historical_discovery"] or forms
        focus = snap["k"].get("focus") or {}
        if focus.get("mastery", 0.2) > 0.75 and "character_adventure" in forms and len(forms) > 2:
            forms.remove("character_adventure")  # expertise reversal: less scaffolding for experts
        return forms

    def rank_forms(self, learner_id: str, snap: dict, topic: str, sensitive: bool) -> list[dict]:
        st = self.state(learner_id)
        x = self.features(snap, topic, sensitive)
        out = []
        for f in self.allowed_forms(snap, sensitive):
            arm = st["bandit"].get(f) or {"A": np.eye(D).tolist(), "b": [0.0] * D}
            A = np.array(arm["A"])
            b = np.array(arm["b"])
            A_inv = np.linalg.inv(A)
            theta = A_inv @ b
            mean = float(theta @ x)
            bonus = float(LINUCB_ALPHA * math.sqrt(x @ A_inv @ x))
            out.append({"form": f, "ucb": round(mean + bonus, 3), "mean": round(mean, 3), "bonus": round(bonus, 3)})
        out.sort(key=lambda r: -r["ucb"])
        return out

    def bandit_update(self, learner_id: str, x: list[float], form: str, reward: float) -> None:
        st = self.state(learner_id)
        arm = st["bandit"].setdefault(form, {"A": np.eye(D).tolist(), "b": [0.0] * D})
        xv = np.array(x)
        arm["A"] = (np.array(arm["A"]) + np.outer(xv, xv)).tolist()
        arm["b"] = (np.array(arm["b"]) + reward * xv).tolist()
        aff = st.setdefault("form_affinity", {})
        aff[form] = round(0.7 * aff.get(form, 0.5) + 0.3 * reward, 3)
        self.db.put_state(learner_id, st)

    def delivery_profile(self, snap: dict) -> dict:
        """Learner state -> pacing for stories, podcasts and review timing."""
        focus = snap["k"].get("focus") or {}
        m = focus.get("mastery", 0.2)
        confused = focus.get("confusion", 0.2) > 0.6
        acc = snap["x"]["accessibility"]
        rate = 0.92 + 0.16 * m
        rate *= 1 + 0.5 * (snap["p"]["podcast_speed"] - 1)
        if "slower_speech" in acc:
            rate *= 0.88
        if confused or snap["c"]["high_effort"]:
            rate *= 0.95
        pause_scale = 1.0 + 0.8 * (1 - m) + (0.3 if confused else 0) + (0.3 if "slower_speech" in acc else 0)
        target_words = {"gentle": 0.8, "balanced": 1.0, "stretch": 1.15}[snap["x"]["desired_challenge"]]
        if snap["x"]["time_budget_min"] <= 5:
            target_words *= 0.75
        return {
            "speaking_rate": round(min(1.12, max(0.78, rate)), 3),
            "pause_scale": round(pause_scale, 2),
            "segment_max_turns": 8,
            "backchannel_max_ratio": 0.2 if m < 0.4 else 0.3,  # fewer interjections while ideas are new
            "repair_turns": 1 if m < 0.5 else 0,
            "length_scale": round(target_words, 2),
            "define_terms": m < 0.5,
            "target_reading_grade": int(snap["x"]["reading_grade"] + (1 if m > 0.7 else 0)),
            "transcript_first": "hearing_impaired" in acc or "transcript" in acc,
            "dyslexia_friendly": "dyslexia_friendly" in acc,
            "humor": snap["p"]["humor"],
        }

    # ------------------------------------------------------------- knowledge updates
    def bkt_update(self, node: dict, score: float, item_kind: str, learn: bool) -> float:
        p = node.get("mastery", 0.2)
        g = P_GUESS["mcq" if item_kind == "mcq" else "open"]
        p_c = p * (1 - P_SLIP) / (p * (1 - P_SLIP) + (1 - p) * g)
        p_w = p * P_SLIP / (p * P_SLIP + (1 - p) * (1 - g))
        post = score * p_c + (1 - score) * p_w
        if learn:
            post = post + (1 - post) * P_TRANSIT
        node["mastery"] = round(min(0.99, max(0.01, post)), 4)
        node["observations"] = node.get("observations", 0) + 1
        return node["mastery"]

    def record_answer(self, learner_id: str, concept_id: str, label: str, *, score: float, confidence: int | None,
                      latency_ms: int | None, item_type: str, item_kind: str, stem: str, session_id: str,
                      item_id: str, misconception: str | None = None, before_instruction: bool = False) -> dict:
        """Update k, f, c from one assessment response. Returns a change log."""
        node = self.graphs.ensure_concept(learner_id, concept_id, label)
        st = self.state(learner_id)
        t = self.now(learner_id)
        before = node["mastery"]
        self.bkt_update(node, score, item_kind, learn=not before_instruction)
        changes: dict[str, Any] = {"concept": concept_id, "mastery_before": round(before, 3),
                                   "mastery_after": node["mastery"]}
        # c: calibration + effort
        if confidence is not None:
            conf = (confidence - 1) / 4
            cal = st["calibration"]
            n = cal["n"] + 1
            cal["brier"] = cal["brier"] + ((conf - score) ** 2 - cal["brier"]) / n
            cal["bias"] = cal["bias"] + ((conf - score) - cal["bias"]) / n
            cal["n"] = n
            node["confidence"] = round(conf if node.get("confidence") is None else 0.7 * node["confidence"] + 0.3 * conf, 3)
        if latency_ms:
            mpw = latency_ms / max(5, len(stem.split()))
            ema = st["effort"]["ms_per_word_ema"]
            ema = mpw if ema is None else 0.7 * ema + 0.3 * mpw
            st["effort"]["ms_per_word_ema"] = round(ema, 1)
            st["effort"]["high_effort"] = ema > 900
        # misconceptions (k) — hypercorrection: confident errors get flagged strongly
        if misconception and score < 0.5:
            strength = 0.4 + (0.4 * ((confidence or 3) - 1) / 4)
            ms = node.setdefault("misconceptions", [])
            existing = next((m for m in ms if m["text"] == misconception), None)
            if existing:
                existing["strength"] = min(1.0, existing["strength"] + 0.3)
            else:
                ms.append({"text": misconception, "strength": round(strength, 2), "first_seen": t})
            self.graphs.add_belief(learner_id, concept_id, misconception, strength,
                                   {"session": session_id, "item": item_id})
            changes["misconception_detected"] = misconception
        elif score >= 0.99 and node.get("misconceptions") and item_type == "misconception_probe":
            for m in node["misconceptions"]:
                m["strength"] = round(max(0.0, m["strength"] - 0.5), 2)
            changes["misconception_weakened"] = True
        node.setdefault("evidence", []).append(
            {"session": session_id, "item": item_id, "type": item_type, "score": score, "ts": t})
        # f: memory (only for post-instruction retrieval)
        if not before_instruction:
            changes.update(self._update_memory(node, score, confidence, t))
        # confusion estimate
        self._apply_signal(node, "correct_answer" if score >= 0.5 else "wrong_answer")
        if confidence is not None and confidence <= 2:
            self._apply_signal(node, "low_confidence")
        self.db.put_state(learner_id, st)
        self.graphs.save_learner(learner_id)
        return changes

    def _update_memory(self, node: dict, score: float, confidence: int | None, t: float) -> dict:
        h = node.get("half_life_days", 1.5)
        conf_ok = confidence is None or confidence >= 3
        if score >= 0.5 and conf_ok:
            h *= 2.5  # successful retrieval lengthens the interval
        elif score >= 0.5:
            h *= 1.4  # correct but unsure
        else:
            h = max(0.25, h * 0.5)  # failure or low confidence shortens it
        node["half_life_days"] = round(h, 3)
        node["last_review"] = t
        # review when predicted recall drops to 80%: dt = h * log2(1/0.8)
        node["next_review"] = t + h * math.log2(1 / 0.8) * DAY
        node.setdefault("retrieval_history", []).append({"ts": t, "score": score, "confidence": confidence})
        return {"half_life_days": node["half_life_days"], "next_review": node["next_review"]}

    def mark_exposed(self, learner_id: str, concept_id: str, label: str, form: str, claims: list[str],
                     related: list[str], prerequisites: list[str]) -> None:
        node = self.graphs.ensure_concept(learner_id, concept_id, label)
        if form not in node.setdefault("contexts_used", []):
            node["contexts_used"].append(form)
        node["claims"] = list(dict.fromkeys(node.get("claims", []) + claims))[:12]
        g = self.graphs.learner(learner_id)
        for pre in prerequisites[:4]:
            pid = slugify(pre)
            if pid != concept_id:  # unassessed prerequisite: no mastery prior until evidence arrives
                self.graphs.add_edge(g, pid, concept_id, "prerequisite")
                g.nodes[pid].setdefault("label", pre)
        for rel in related[:5]:
            rid = slugify(rel)
            if rid != concept_id:
                self.graphs.add_edge(g, concept_id, rid, "semantic")
        if node.get("next_review") is None:
            node["last_review"] = self.now(learner_id)
            node["next_review"] = node["last_review"] + node["half_life_days"] * math.log2(1 / 0.8) * DAY
        st = self.state(learner_id)
        st["recent_topics"] = ([concept_id] + [c for c in st.get("recent_topics", []) if c != concept_id])[:10]
        key = slugify(label)  # requesting a topic is (weak) evidence of interest in it
        st["interests"][key] = round(min(1.5, st["interests"].get(key, 0) + 0.15), 3)
        self.db.put_state(learner_id, st)
        self.graphs.save_learner(learner_id)

    def due_reviews(self, learner_id: str) -> list[dict]:
        g = self.graphs.learner(learner_id)
        t = self.now(learner_id)
        due = []
        for nid, n in g.nodes(data=True):
            if n.get("kind") == "concept" and n.get("next_review") and n["next_review"] <= t:
                due.append({"concept": nid, "label": n.get("label", nid),
                            "retrievability": self.retrievability(n, t), "mastery": n.get("mastery"),
                            "overdue_days": round((t - n["next_review"]) / DAY, 2),
                            "contexts_used": n.get("contexts_used", [])})
        return sorted(due, key=lambda d: d["retrievability"] or 0)

    # ------------------------------------------------------------- behavioural signals
    def _apply_signal(self, node: dict, signal: str, explicit: bool = False) -> float:
        lr = SIGNAL_LR.get(signal, 1.0)
        delta = math.log(lr)
        if not explicit:
            delta = max(-MAX_SINGLE_UPDATE, min(MAX_SINGLE_UPDATE, delta))
        node["confusion_logit"] = max(-5.0, min(5.0, node.get("confusion_logit", -1.386) + delta))
        node["confusion_signals"] = node.get("confusion_signals", 0) + 1
        return _sigmoid(node["confusion_logit"])

    def observe_event(self, learner_id: str, session_id: str | None, event_type: str, concept_id: str | None,
                      label: str | None = None, payload: dict | None = None) -> dict:
        """Update e and confusion estimates; may return a clarifying question."""
        payload = payload or {}
        st = self.state(learner_id)
        if event_type != "rating" and not self.db.get_consent(learner_id)["store_behavior"]:
            return {"engagement": st["engagement"], "ignored": "no consent to use behaviour"}  # neither stored nor used
        self.db.log_event(learner_id, session_id, event_type, concept_id, payload)
        if event_type in ENGAGEMENT_SIGNAL:
            st["engagement"] = round(0.85 * st["engagement"] + 0.15 * ENGAGEMENT_SIGNAL[event_type], 3)
        if event_type == "rating" and "value" in payload:
            st["engagement"] = round(0.7 * st["engagement"] + 0.3 * (payload["value"] - 1) / 4, 3)
        result: dict[str, Any] = {"engagement": st["engagement"]}
        if concept_id and event_type in SIGNAL_LR:
            node = self.graphs.ensure_concept(learner_id, concept_id, label)
            p = self._apply_signal(node, event_type)
            result["confusion"] = round(p, 3)
            entropy = -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
            recently_asked = node.get("last_clarification") and time.time() - node["last_clarification"] < 600
            if 0.45 <= p < 0.75 and node.get("confusion_signals", 0) >= 2 and not recently_asked:
                node["last_clarification"] = time.time()
                q = self._clarifying_question(event_type, node.get("label", concept_id), payload)
                st["pending_clarification"] = {"concept": concept_id, "question": q, "asked": time.time()}
                result["clarifying_question"] = {"concept": concept_id, "text": q, "uncertainty": round(entropy, 2),
                                                 "options": ["Yes, explain it differently", "No, I've got it"]}
            elif p >= 0.75:
                result["adaptation"] = "likely confused: slower pacing, alternative explanation, earlier review"
                node["next_review"] = min(node.get("next_review") or 1e18, self.now(learner_id) + 0.25 * DAY)
            self.graphs.save_learner(learner_id)
        self.db.put_state(learner_id, st)
        return result

    @staticmethod
    def _clarifying_question(event_type: str, label: str, payload: dict) -> str:
        cue = {
            "replay": "You replayed the part about",
            "seek_back": "You went back to the part about",
            "long_pause": "You paused for a while around",
            "repeated_search": "You've looked up",
            "wrong_answer": "That question on",
            "low_confidence": "You weren't sure about",
            "slow_response": "You took your time on",
        }.get(event_type, "I noticed some signals around")
        return f"{cue} {label}. Was anything unclear, or would a different example help?"

    def resolve_clarification(self, learner_id: str, concept_id: str, confused: bool) -> dict:
        node = self.graphs.ensure_concept(learner_id, concept_id)
        p = self._apply_signal(node, "clarification_request" if confused else "got_it", explicit=True)
        if confused:
            node["next_review"] = self.now(learner_id) + 0.1 * DAY
        st = self.state(learner_id)
        st["pending_clarification"] = None
        self.db.put_state(learner_id, st)
        self.graphs.save_learner(learner_id)
        return {"confusion": round(p, 3),
                "action": "regenerate with an alternative explanation" if confused else "continue"}
