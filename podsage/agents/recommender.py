"""Recommendation Engine.

Uses the same learner state to balance interests, knowledge gaps, prerequisite
value, forgetting risk and exploratory learning. Most recommendations support
current goals or repair incomplete understanding; a reserved exploration slot
introduces a distant topic to avoid narrow recommendation loops.
"""
from __future__ import annotations

import random

from ..storage.graphstore import GraphStore
from ..textutils import jaccard, slugify, term_set

EXPLORATION_TOPICS = [
    "how vaccines train the immune system", "plate tectonics", "black holes", "supply and demand",
    "the water cycle", "how neural networks learn", "the printing press", "natural selection",
    "how bridges carry loads", "ocean tides", "the placebo effect", "prime numbers", "how batteries work",
    "the Silk Road", "photosynthesis", "Newton's laws of motion", "climate feedback loops", "how memory works",
]
WEIGHTS = {"interest": 0.25, "gap": 0.25, "prerequisite": 0.2, "forgetting": 0.25, "novelty": 0.05}


class Recommender:
    def __init__(self, graphs: GraphStore):
        self.graphs = graphs

    def recommend(self, snap: dict, k: int = 5, seed: int | None = None) -> list[dict]:
        g = self.graphs.learner(snap["learner_id"])
        gc = self.graphs.concepts
        concepts = snap["k"]["concepts"]
        interests = snap["p"]["interest_weights"]
        recent = set()
        for c in concepts:
            recent |= term_set(c.replace("-", " "))
        cands: dict[str, dict] = {}

        def interest_of(label: str) -> float:
            ts = term_set(label)
            return min(1.0, max([w for k_, w in interests.items() if ts & term_set(k_.replace("-", " "))] or [0.0]))

        def add(cid: str, label: str, parent: str = "", **kw) -> None:
            c = cands.setdefault(cid, {"concept": cid, "label": label, "topic": label, "reasons": [], "interest": interest_of(label),
                                       "gap": 0.0, "prerequisite": 0.0, "forgetting": 0.0, "novelty": 0.0})
            if parent and len(label.split()) == 1:  # "field" alone is ambiguous; "field (Higgs mechanism)" is not
                c["topic"] = f"{label} ({parent})"
            for key, val in kw.items():
                if key == "reason":
                    if val not in c["reasons"]:
                        c["reasons"].append(val)
                else:
                    c[key] = max(c[key], val)

        # 1) seen concepts: gaps and forgetting risk
        for cid, c in concepts.items():
            r = c["retrievability"]
            if c["mastery"] < 0.6 and c["observations"] > 0:
                add(cid, c["label"], gap=1 - c["mastery"], reason=f"repair: mastery {c['mastery']:.0%}")
            if r is not None and c["mastery"] >= 0.4 and r < 0.85:
                add(cid, c["label"], forgetting=1 - r, reason=f"review: predicted recall {r:.0%}")
            if c["misconceptions"]:
                add(cid, c["label"], gap=0.9, reason=f"misconception to fix: {c['misconceptions'][0]}")
        # 2) unseen neighbours: prerequisites first, then related concepts
        for cid in list(concepts):
            for graph in (g, gc):
                if cid not in graph:
                    continue
                for pre in graph.predecessors(cid):
                    e = graph.edges[pre, cid]
                    if e.get("type") == "prerequisite" and pre not in concepts:
                        lbl = graph.nodes[pre].get("label", pre)
                        add(pre, lbl, concepts[cid]["label"], prerequisite=0.9, gap=0.6, reason=f"prerequisite for {concepts[cid]['label']}")
                for nxt in graph.successors(cid):
                    e = graph.edges[cid, nxt]
                    if nxt in concepts or graph.nodes[nxt].get("kind") == "belief":
                        continue
                    lbl = graph.nodes[nxt].get("label", nxt)
                    ready = concepts[cid]["mastery"] >= 0.6
                    if e.get("type") == "prerequisite":
                        add(nxt, lbl, concepts[cid]["label"], prerequisite=0.6 if ready else 0.3, gap=0.5,
                            reason=f"builds on {concepts[cid]['label']}" + (" (you're ready)" if ready else ""))
                    elif e.get("type") in ("semantic", "causal"):
                        add(nxt, lbl, concepts[cid]["label"], gap=0.4, reason=f"related to {concepts[cid]['label']}")
        # 3) interest-driven topics from the global concept graph
        for cid, n in gc.nodes(data=True):
            if cid not in concepts and interest_of(n.get("label", cid)) > 0:
                add(cid, n.get("label", cid), gap=0.5, reason="matches your interests")
        for c in cands.values():
            c["score"] = round(sum(WEIGHTS[f] * c[f] for f in WEIGHTS), 3)
        ranked, seen = [], []
        for c in sorted(cands.values(), key=lambda c: -c["score"]):
            ts = term_set(c["label"])
            if any(jaccard(ts, o) >= 0.5 for o in seen):  # drop near-duplicate concepts
                continue
            seen.append(ts)
            ranked.append(c)
        out = [dict(c, slot="goal") for c in ranked[: max(1, k - 1)]]
        # 4) exploration slot: a topic distant from everything recent
        rng = random.Random(seed)
        far = [t for t in EXPLORATION_TOPICS if slugify(t) not in concepts and slugify(t) not in cands
               and jaccard(term_set(t), recent) < 0.1]
        if far:
            t = rng.choice(far)
            out.append({"concept": slugify(t), "label": t, "score": None, "slot": "explore",
                        "reasons": ["explore something new — keeps recommendations from narrowing"],
                        "interest": 0, "gap": 0, "prerequisite": 0, "forgetting": 0, "novelty": 1.0})
        return out[:k]
