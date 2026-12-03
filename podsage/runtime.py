"""Wires all components together and provides a per-session event bus."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict

import httpx

from .agents.assessment import AssessmentAgent, Gamification
from .agents.council import EvidenceCouncil
from .agents.learner import LearnerStateAgent
from .agents.podcast import PodcastAgent
from .agents.recommender import Recommender
from .agents.story import StoryAgent
from .agents.studio import Studio
from .audio.producer import AudioProducer
from .audio.tts import TTSEngine
from .config import Settings
from .llm import LLM
from .retrieval import Retriever
from .storage.db import DB
from .storage.graphstore import GraphStore
from .storage.vectorstore import SourceStore

log = logging.getLogger("podsage")


class EventBus:
    """Append-only per-session event log with async subscribers (for SSE)."""

    def __init__(self) -> None:
        self.logs: dict[str, list[dict]] = defaultdict(list)
        self.done: set[str] = set()
        self._waiters: dict[str, asyncio.Event] = {}

    def emit(self, session_id: str | None, stage: str, message: str, **data) -> None:
        if not session_id:
            return
        ev = {"i": len(self.logs[session_id]), "t": round(time.time(), 3), "stage": stage, "message": message, **data}
        self.logs[session_id].append(ev)
        if stage in ("done", "error"):
            self.done.add(session_id)
        w = self._waiters.get(session_id)
        if w:
            w.set()

    async def stream(self, session_id: str, start: int = 0):
        i = start
        while True:
            log_ = self.logs.get(session_id, [])
            while i < len(log_):
                yield log_[i]
                i += 1
            if session_id in self.done:
                return
            ev = self._waiters.setdefault(session_id, asyncio.Event())
            ev.clear()
            try:
                await asyncio.wait_for(ev.wait(), timeout=15)
            except asyncio.TimeoutError:
                yield {"stage": "keepalive"}


def _ollama_embedder(settings: Settings):
    if not settings.embed_model:
        return None

    def embed(texts: list[str]) -> list[list[float]]:
        r = httpx.post(f"{settings.ollama_url}/api/embed", json={"model": settings.embed_model, "input": texts}, timeout=60)
        r.raise_for_status()
        return r.json()["embeddings"]

    return embed


class Runtime:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.settings.ensure_dirs()
        s = self.settings
        self.bus = EventBus()
        self.llm = LLM(s)
        self.db = DB(s.db_path)
        self.graphs = GraphStore(s.graph_dir)
        self.store = SourceStore(self.db, embedder=_ollama_embedder(s))
        self.retriever = Retriever(self.store, web=s.web_retrieval)
        self.learner = LearnerStateAgent(self.db, self.graphs)
        self.council = EvidenceCouncil(self.llm, self.retriever, self.bus.emit)
        self.stories = StoryAgent(self.llm)
        self.podcast = PodcastAgent(self.llm, s.host_voice, s.guest_voice)
        self.tts = TTSEngine(s.tts_backend)
        self.producer = AudioProducer(self.tts, s.media_dir)
        self.assessment = AssessmentAgent(self.llm)
        self.gamification = Gamification(self.db)
        self.recommender = Recommender(self.graphs)
        self.studio = Studio(self.llm, self.store)
        self.tasks: dict[str, asyncio.Task] = {}
        from .orchestrator import Orchestrator

        self.orchestrator = Orchestrator(self)

    async def startup(self, warm: bool = True) -> dict:
        info = await self.llm.probe()
        n = self.retriever.ingest_corpus(self.settings.corpus_dir)
        info["corpus_docs_ingested"] = n
        if warm:
            asyncio.create_task(self.llm.warmup())
            asyncio.create_task(asyncio.to_thread(self.tts.load))
        from .seed import seed_learners

        seed_learners(self)
        return info

    async def shutdown(self) -> None:
        await self.llm.close()
