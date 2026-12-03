"""Graph store: one learner knowledge graph per learner plus a global concept
graph, persisted as NetworkX node-link JSON.

Learner graph nodes
  * ``concept`` nodes: mastery (BKT), misconceptions, confidence, retrieval
    history, supporting assessment evidence, memory half-life, confusion.
  * ``belief`` nodes: a detected misconception held by the learner.
Edges: prerequisite, causal, analogy, semantic, conflict (belief vs. accepted
explanation).
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import networkx as nx
from networkx.readwrite import json_graph

EDGE_TYPES = {"prerequisite", "causal", "analogy", "semantic", "conflict"}

DEFAULT_CONCEPT = {
    "kind": "concept",
    "mastery": 0.2,  # BKT P(L), prior for an unseen concept
    "observations": 0,
    "misconceptions": [],
    "confidence": None,
    "retrieval_history": [],
    "evidence": [],
    "half_life_days": 1.5,
    "last_review": None,
    "next_review": None,
    "contexts_used": [],
    "confusion_logit": -1.386,  # logit(0.2)
    "confusion_signals": 0,
    "last_clarification": None,
    "claims": [],
}


class GraphStore:
    def __init__(self, directory: Path):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, nx.DiGraph] = {}
        self._lock = threading.RLock()

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str) -> nx.DiGraph:
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            p = self._path(key)
            if p.exists():
                g = json_graph.node_link_graph(json.loads(p.read_text()), directed=True, edges="links")
            else:
                g = nx.DiGraph()
            self._cache[key] = g
            return g

    def save(self, key: str) -> None:
        with self._lock:
            g = self._cache.get(key)
            if g is None:
                return
            data = json_graph.node_link_data(g, edges="links")
            tmp = self._path(key).with_suffix(".tmp")
            tmp.write_text(json.dumps(data, default=str))
            tmp.replace(self._path(key))

    def learner(self, learner_id: str) -> nx.DiGraph:
        return self.get(f"learner_{learner_id}")

    def save_learner(self, learner_id: str) -> None:
        self.save(f"learner_{learner_id}")

    @property
    def concepts(self) -> nx.DiGraph:
        return self.get("_global_concepts")

    def save_concepts(self) -> None:
        self.save("_global_concepts")

    # -- learner graph helpers ------------------------------------------------
    def ensure_concept(self, learner_id: str, concept_id: str, label: str | None = None) -> dict:
        g = self.learner(learner_id)
        if concept_id not in g:
            attrs = json.loads(json.dumps(DEFAULT_CONCEPT))
            attrs.update(label=label or concept_id.replace("-", " "), created=time.time())
            g.add_node(concept_id, **attrs)
        return g.nodes[concept_id]

    def add_edge(self, key_graph: nx.DiGraph, src: str, dst: str, etype: str, **attrs) -> None:
        if etype not in EDGE_TYPES:
            raise ValueError(etype)
        for n in (src, dst):
            if n not in key_graph:
                key_graph.add_node(n, kind="concept", label=n.replace("-", " "))
        key_graph.add_edge(src, dst, type=etype, **attrs)

    def add_belief(self, learner_id: str, concept_id: str, text: str, strength: float, evidence: dict) -> str:
        from ..textutils import slugify

        g = self.learner(learner_id)
        bid = f"belief:{slugify(text)[:40]}"
        if bid not in g:
            g.add_node(bid, kind="belief", label=text, strength=strength, evidence=[evidence])
        else:
            n = g.nodes[bid]
            n["strength"] = min(1.0, n.get("strength", 0) + 0.5 * strength)
            n.setdefault("evidence", []).append(evidence)
        g.add_edge(bid, concept_id, type="conflict", note="learner belief vs accepted explanation")
        return bid

    def export(self, key: str) -> dict:
        return json_graph.node_link_data(self.get(key), edges="links")
