"""Relational store (SQLite): consent, structured user information, sessions,
interaction logs, assessment answers, gamification, human review and
preference data."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS learners (
  id TEXT PRIMARY KEY, name TEXT, profile_json TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS consent (
  learner_id TEXT PRIMARY KEY, store_behavior INTEGER DEFAULT 1, store_content INTEGER DEFAULT 1,
  leaderboard INTEGER DEFAULT 0, research_use INTEGER DEFAULT 0, updated_at REAL);
CREATE TABLE IF NOT EXISTS learner_state (
  learner_id TEXT PRIMARY KEY, state_json TEXT, updated_at REAL);
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, learner_id TEXT, topic TEXT, mode TEXT, profile TEXT, status TEXT,
  created_at REAL, finished_at REAL, result_json TEXT, metrics_json TEXT);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, learner_id TEXT, session_id TEXT, type TEXT, concept TEXT,
  payload_json TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS answers (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, learner_id TEXT, item_id TEXT, concept TEXT,
  item_type TEXT, score REAL, confidence INTEGER, latency_ms INTEGER, attempt INTEGER, response TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS points (
  id INTEGER PRIMARY KEY AUTOINCREMENT, learner_id TEXT, kind TEXT, amount INTEGER, reason TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS badges (
  learner_id TEXT, badge TEXT, ts REAL, PRIMARY KEY (learner_id, badge));
CREATE TABLE IF NOT EXISTS review_queue (
  id TEXT PRIMARY KEY, kind TEXT, session_id TEXT, learner_id TEXT, reason TEXT, priority INTEGER,
  payload_json TEXT, status TEXT, reviewer TEXT, decision_json TEXT, created_at REAL, decided_at REAL);
CREATE TABLE IF NOT EXISTS preferences (
  id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, session_id TEXT, context TEXT, chosen TEXT,
  rejected TEXT, source TEXT, meta_json TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS outcomes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, learner_id TEXT, arm TEXT, reward REAL,
  details_json TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS human_ratings (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, target TEXT, rater TEXT, ratings_json TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS sources (
  id TEXT PRIMARY KEY, title TEXT, url TEXT, tier REAL, kind TEXT, namespace TEXT, retrieved_at REAL);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT, source_id TEXT, namespace TEXT, text TEXT, meta_json TEXT,
  embedding BLOB, created_at REAL);
CREATE TABLE IF NOT EXISTS studio (
  id TEXT PRIMARY KEY, learner_id TEXT, concept TEXT, text TEXT, feedback_json TEXT, status TEXT,
  audio TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS source_evaluations (
  id INTEGER PRIMARY KEY AUTOINCREMENT, learner_id TEXT, session_id TEXT, claim_id INTEGER,
  verdict TEXT, ts REAL);
CREATE INDEX IF NOT EXISTS idx_events_learner ON events(learner_id, ts);
CREATE INDEX IF NOT EXISTS idx_answers_learner ON answers(learner_id, ts);
CREATE INDEX IF NOT EXISTS idx_chunks_ns ON chunks(namespace);
"""


def now() -> float:
    return time.time()


def new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:10]}"


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # -- generic helpers -------------------------------------------------
    def execute(self, sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def query(self, sql: str, params: tuple | list = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple | list = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    # -- learners & consent -----------------------------------------------
    def upsert_learner(self, learner_id: str, name: str, profile: dict) -> None:
        self.execute(
            "INSERT INTO learners(id,name,profile_json,created_at) VALUES(?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET name=excluded.name, profile_json=excluded.profile_json",
            (learner_id, name, json.dumps(profile), now()),
        )

    def get_learner(self, learner_id: str) -> dict | None:
        row = self.one("SELECT * FROM learners WHERE id=?", (learner_id,))
        if row:
            row["profile"] = json.loads(row.pop("profile_json") or "{}")
        return row

    def list_learners(self) -> list[dict]:
        rows = self.query("SELECT id,name,profile_json FROM learners ORDER BY created_at")
        for r in rows:
            r["profile"] = json.loads(r.pop("profile_json") or "{}")
        return rows

    def set_consent(self, learner_id: str, **flags: Any) -> dict:
        cur = self.get_consent(learner_id)
        cur.update({k: int(bool(v)) for k, v in flags.items() if k in cur})
        self.execute(
            "INSERT OR REPLACE INTO consent(learner_id,store_behavior,store_content,leaderboard,research_use,updated_at)"
            " VALUES(?,?,?,?,?,?)",
            (learner_id, cur["store_behavior"], cur["store_content"], cur["leaderboard"], cur["research_use"], now()),
        )
        return cur

    def get_consent(self, learner_id: str) -> dict:
        row = self.one("SELECT * FROM consent WHERE learner_id=?", (learner_id,))
        base = {"store_behavior": 1, "store_content": 1, "leaderboard": 0, "research_use": 0}
        if row:
            base.update({k: row[k] for k in base})
        return base

    def get_state(self, learner_id: str) -> dict:
        row = self.one("SELECT state_json FROM learner_state WHERE learner_id=?", (learner_id,))
        return json.loads(row["state_json"]) if row else {}

    def put_state(self, learner_id: str, state: dict) -> None:
        self.execute(
            "INSERT OR REPLACE INTO learner_state(learner_id,state_json,updated_at) VALUES(?,?,?)",
            (learner_id, json.dumps(state), now()),
        )

    # -- sessions ---------------------------------------------------------
    def create_session(self, session_id: str, learner_id: str, topic: str, mode: str, profile: str) -> None:
        self.execute(
            "INSERT INTO sessions(id,learner_id,topic,mode,profile,status,created_at) VALUES(?,?,?,?,?,?,?)",
            (session_id, learner_id, topic, mode, profile, "running", now()),
        )

    def finish_session(self, session_id: str, status: str, result: dict, metrics: dict) -> None:
        self.execute(
            "UPDATE sessions SET status=?, finished_at=?, result_json=?, metrics_json=? WHERE id=?",
            (status, now(), json.dumps(result, default=str), json.dumps(metrics, default=str), session_id),
        )

    def update_session_result(self, session_id: str, result: dict) -> None:
        self.execute("UPDATE sessions SET result_json=? WHERE id=?", (json.dumps(result, default=str), session_id))

    def get_session(self, session_id: str) -> dict | None:
        row = self.one("SELECT * FROM sessions WHERE id=?", (session_id,))
        if row:
            row["result"] = json.loads(row.pop("result_json") or "{}")
            row["metrics"] = json.loads(row.pop("metrics_json") or "{}")
        return row

    def list_sessions(self, learner_id: str | None = None, limit: int = 50) -> list[dict]:
        if learner_id:
            return self.query(
                "SELECT id,learner_id,topic,mode,profile,status,created_at,finished_at FROM sessions "
                "WHERE learner_id=? ORDER BY created_at DESC LIMIT ?",
                (learner_id, limit),
            )
        return self.query(
            "SELECT id,learner_id,topic,mode,profile,status,created_at,finished_at FROM sessions "
            "ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )

    # -- interaction data -------------------------------------------------
    def log_event(self, learner_id: str, session_id: str | None, type_: str, concept: str | None, payload: dict) -> None:
        if not self.get_consent(learner_id)["store_behavior"]:
            return
        self.execute(
            "INSERT INTO events(learner_id,session_id,type,concept,payload_json,ts) VALUES(?,?,?,?,?,?)",
            (learner_id, session_id, type_, concept, json.dumps(payload), now()),
        )

    def add_answer(self, **a: Any) -> None:
        self.execute(
            "INSERT INTO answers(session_id,learner_id,item_id,concept,item_type,score,confidence,latency_ms,attempt,"
            "response,ts) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                a["session_id"], a["learner_id"], a["item_id"], a["concept"], a["item_type"], a["score"],
                a.get("confidence"), a.get("latency_ms"), a.get("attempt", 1), a.get("response", ""), now(),
            ),
        )

    # -- human review & preference data ------------------------------------
    def enqueue_review(self, kind: str, session_id: str | None, learner_id: str | None, reason: str,
                       payload: dict, priority: int = 1) -> str:
        rid = new_id("rv_")
        self.execute(
            "INSERT INTO review_queue(id,kind,session_id,learner_id,reason,priority,payload_json,status,created_at)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (rid, kind, session_id, learner_id, reason, priority, json.dumps(payload, default=str), "pending", now()),
        )
        return rid

    def add_preference(self, kind: str, session_id: str | None, context: str, chosen: str, rejected: str,
                       source: str, meta: dict | None = None) -> None:
        self.execute(
            "INSERT INTO preferences(kind,session_id,context,chosen,rejected,source,meta_json,created_at)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (kind, session_id, context, chosen, rejected, source, json.dumps(meta or {}), now()),
        )
