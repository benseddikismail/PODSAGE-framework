"""Retrievable sources and semantic memories.

A sparse BM25 index is always available. If ``PODSAGE_EMBED_MODEL`` names an
Ollama embedding model (e.g. ``nomic-embed-text``), dense embeddings are
stored alongside each chunk and retrieval becomes a hybrid of the two scores.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..textutils import bm25_idf, chunk_words, content_terms
from .db import DB, now


@dataclass
class Passage:
    pid: int  # chunk row id
    source_id: str
    title: str
    url: str
    tier: float
    text: str
    score: float = 0.0
    kind: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class SourceStore:
    def __init__(self, db: DB, embedder=None):
        self.db = db
        self.embedder = embedder  # sync callable(list[str]) -> list[list[float]] | None
        self._lock = threading.RLock()
        self._index: dict[str, dict] = {}  # namespace -> index

    # -- ingestion -----------------------------------------------------------
    def has_source(self, url_or_id: str) -> bool:
        return bool(self.db.one("SELECT id FROM sources WHERE url=? OR id=?", (url_or_id, url_or_id)))

    def add_document(self, title: str, url: str, text: str, tier: float, kind: str,
                     namespace: str = "sources") -> str:
        sid = "src_" + hashlib.sha1((url or title).encode()).hexdigest()[:12]
        if self.has_source(sid):
            return sid
        self.db.execute(
            "INSERT INTO sources(id,title,url,tier,kind,namespace,retrieved_at) VALUES(?,?,?,?,?,?,?)",
            (sid, title, url, tier, kind, namespace, now()),
        )
        chunks = chunk_words(text)
        embeddings = self._embed(chunks)
        for i, ch in enumerate(chunks):
            emb = None
            if embeddings and i < len(embeddings):
                emb = np.asarray(embeddings[i], dtype=np.float32).tobytes()
            self.db.execute(
                "INSERT INTO chunks(source_id,namespace,text,meta_json,embedding,created_at) VALUES(?,?,?,?,?,?)",
                (sid, namespace, ch, json.dumps({"title": title, "url": url, "tier": tier, "kind": kind, "i": i}),
                 emb, now()),
            )
        self._invalidate(namespace)
        return sid

    def _embed(self, texts: list[str]) -> list[list[float]] | None:
        if not self.embedder or not texts:
            return None
        try:
            return self.embedder(texts)
        except Exception:
            return None

    def add_memory(self, learner_id: str, text: str, meta: dict | None = None) -> None:
        """Semantic memory for a learner (e.g. which analogy worked)."""
        ns = f"mem:{learner_id}"
        self.db.execute(
            "INSERT INTO chunks(source_id,namespace,text,meta_json,created_at) VALUES(?,?,?,?,?)",
            ("memory", ns, text, json.dumps(meta or {}), now()),
        )
        self._invalidate(ns)

    def recall(self, learner_id: str, query: str, k: int = 3) -> list[str]:
        return [p.text for p in self.search(query, k=k, namespace=f"mem:{learner_id}")]

    # -- indexing --------------------------------------------------------------
    def _invalidate(self, namespace: str) -> None:
        with self._lock:
            self._index.pop(namespace, None)

    def _build(self, namespace: str) -> dict:
        with self._lock:
            if namespace in self._index:
                return self._index[namespace]
            rows = self.db.query(
                "SELECT id,source_id,text,meta_json,embedding FROM chunks WHERE namespace=? ORDER BY id", (namespace,)
            )
            docs = [content_terms(r["text"]) for r in rows]
            tfs = [Counter(d) for d in docs]
            df: Counter = Counter()
            for d in docs:
                df.update(set(d))
            n = len(docs)
            avgdl = sum(len(d) for d in docs) / max(1, n)
            idf = {t: bm25_idf(n, c) for t, c in df.items()}
            embs = None
            if rows and all(r["embedding"] for r in rows):
                embs = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
            idx = {"rows": rows, "tfs": tfs, "lens": [len(d) for d in docs], "avgdl": avgdl, "idf": idf, "embs": embs}
            self._index[namespace] = idx
            return idx

    def search(self, query: str, k: int = 6, namespace: str = "sources", max_per_source: int = 3,
               query_embedding: list[float] | None = None) -> list[Passage]:
        idx = self._build(namespace)
        rows = idx["rows"]
        if not rows:
            return []
        q = content_terms(query)
        k1, b = 1.5, 0.75
        scores = np.zeros(len(rows))
        for i, tf in enumerate(idx["tfs"]):
            s = 0.0
            dl = idx["lens"][i]
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += idx["idf"].get(t, 0) * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / idx["avgdl"]))
            scores[i] = s
        if idx["embs"] is not None and query_embedding is None:
            qe = self._embed([query])
            query_embedding = qe[0] if qe else None
        if idx["embs"] is not None and query_embedding is not None:
            qe = np.asarray(query_embedding, dtype=np.float32)
            qe = qe / (np.linalg.norm(qe) + 1e-9)
            dense = idx["embs"] @ qe
            sparse = scores / (scores.max() + 1e-9)
            scores = 0.5 * sparse + 0.5 * dense
        # Boost the lead passages of a source (encyclopedia intros are dense in definitions).
        out: list[Passage] = []
        per_source: Counter = Counter()
        for i in np.argsort(-scores):
            if scores[i] <= 0 or len(out) >= k:
                break
            r = rows[i]
            if per_source[r["source_id"]] >= max_per_source:
                continue
            meta = json.loads(r["meta_json"] or "{}")
            per_source[r["source_id"]] += 1
            out.append(Passage(r["id"], r["source_id"], meta.get("title", ""), meta.get("url", ""),
                               float(meta.get("tier", 0.5)), r["text"], round(float(scores[i]), 3),
                               meta.get("kind", "")))
        return out

    def top_score_for(self, query: str, namespace: str = "sources") -> float:
        res = self.search(query, k=1, namespace=namespace)
        if not res:
            return 0.0
        q = content_terms(query)
        # normalise by an ideal score so the threshold is query-length independent
        return res[0].score / max(1.0, math.log(2 + len(q)) * len(q))

    def sources(self) -> list[dict]:
        return self.db.query(
            "SELECT s.*, (SELECT COUNT(*) FROM chunks c WHERE c.source_id=s.id) AS n_chunks FROM sources s "
            "ORDER BY retrieved_at DESC"
        )
