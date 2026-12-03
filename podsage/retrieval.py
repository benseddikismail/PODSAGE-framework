"""Grounding tools: local corpus ingestion and open web retrieval (Wikipedia /
Simple English Wikipedia REST APIs, no API key). Retrieved documents are
cached in the source store so later sessions work offline."""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import httpx

from .storage.vectorstore import Passage, SourceStore

log = logging.getLogger("podsage.retrieval")
# Generic by default so no personal or project details are sent; heavy users should set contact details of their own.
UA = {"User-Agent": os.getenv("PODSAGE_USER_AGENT", "local-learning-prototype/0.1")}

TIERS = {"curated": 0.9, "encyclopedia": 0.75, "encyclopedia_simple": 0.7, "learner": 0.3}


class Retriever:
    def __init__(self, store: SourceStore, web: bool = True):
        self.store = store
        self.web = web

    def ingest_corpus(self, corpus_dir: Path) -> int:
        n = 0
        for p in sorted(corpus_dir.glob("**/*")):
            if p.suffix.lower() not in {".md", ".txt"} or p.name.startswith("_") or self.store.has_source(f"file://{p.name}"):
                continue
            text = p.read_text(errors="ignore")
            m = re.search(r"^#\s+(.+)$", text, re.M)
            title = m.group(1).strip() if m else p.stem.replace("_", " ")
            src = re.search(r"^source:\s*(\S+)", text, re.M | re.I)
            self.store.add_document(title, src.group(1) if src else f"file://{p.name}", text, TIERS["curated"], "curated")
            n += 1
        return n

    def ingest_text(self, title: str, text: str, url: str = "") -> str:
        return self.store.add_document(title, url or f"upload://{title}", text, TIERS["curated"], "curated")

    async def _wiki_pages(self, query: str, host: str, n: int) -> list[dict]:
        async with httpx.AsyncClient(headers=UA, timeout=15) as c:
            r = await c.get(f"https://{host}/w/api.php", params={
                "action": "query", "list": "search", "srsearch": query, "srlimit": n, "format": "json"})
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:120]}")
            hits = r.json().get("query", {}).get("search", [])
            pages = []
            for h in hits[:n]:
                r2 = await c.get(f"https://{host}/w/api.php", params={
                    "action": "query", "prop": "extracts|info", "explaintext": 1, "exsectionformat": "wiki",
                    "inprop": "url", "titles": h["title"], "format": "json", "redirects": 1})
                for page in r2.json().get("query", {}).get("pages", {}).values():
                    text = page.get("extract", "")
                    # Drop reference-like tail sections.
                    text = re.split(r"\n==\s*(See also|References|Notes|Further reading|External links)\s*==", text)[0]
                    if len(text.split()) > 60:
                        pages.append({"title": page["title"], "url": page.get("fullurl", ""), "text": text[:12000]})
            return pages

    async def fetch_web(self, query: str, simple: bool = False, n_pages: int = 2) -> int:
        added = 0
        targets = [("en.wikipedia.org", "encyclopedia", n_pages)]
        if simple:
            targets.insert(0, ("simple.wikipedia.org", "encyclopedia_simple", 1))
        for host, kind, n in targets:
            try:
                pages = await self._wiki_pages(query, host, n)
            except Exception as e:
                log.warning("web retrieval failed for %s on %s: %s", query, host, e)
                continue
            for pg in pages:
                if self.store.has_source(pg["url"]):
                    continue
                self.store.add_document(pg["title"], pg["url"], pg["text"], TIERS[kind], kind)
                added += 1
        return added

    async def retrieve(self, query: str, k: int = 6, simple: bool = False) -> tuple[list[Passage], dict]:
        """Local-first retrieval; falls back to the web when local coverage is weak."""
        info = {"query": query, "web_fetched": 0, "local_score": 0.0}
        info["local_score"] = round(self.store.top_score_for(query), 3)
        if self.web and info["local_score"] < 0.9:
            info["web_fetched"] = await self.fetch_web(query, simple=simple)
        passages = self.store.search(query, k=k)
        info["sources"] = sorted({p.title for p in passages})
        return passages, info
