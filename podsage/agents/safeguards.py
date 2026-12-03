"""Safeguards used *inside* the Evidence Council (not only after generation):
request moderation, safety-critical domain detection, PII scrubbing, age
checks and automatic factual-support checks of generated text."""
from __future__ import annotations

import re

from ..textutils import sentences, support, syllables, term_set

# Word-prefix patterns (matched with a leading word boundary).
SENSITIVE_DOMAINS = {
    "medical": ["disease", "symptom", "diagnos", "medicine", "medication", "drug", "dosage", "vaccin", "cancer",
                "diabet", "treatment", "therap", "surgery", "infection", "virus", "antibiotic", "mental health",
                "depression", "pregnan", "insulin", "heart attack", "allerg", "immun"],
    "legal": ["legal", "court", "lawsuit", "lawyer", "attorney", "contract law", "tenant", "visa", "immigration",
              "copyright", "liabilit", "criminal law"],
    "financial": ["invest", "stock market", "loan", "mortgage", "taxes", "income tax", "credit card", "debt",
                  "retirement", "interest rate", "compound interest", "crypto", "insurance", "pension"],
    "safety": ["electrical safety", "first aid", "cpr", "fire safety", "poison", "earthquake safety", "hazardous",
               "toxic"],
}


def _count(text: str, kws: list[str]) -> int:
    return sum(len(re.findall(r"\b" + re.escape(k), text)) for k in kws)


BLOCKED_PATTERNS = [
    r"\b(make|build|synthesi[sz]e|cook)\b.{0,40}\b(bomb|explosive|nerve agent|meth|ricin|bioweapon)\b",
    r"\bhow to (kill|poison|stalk|hurt)\b",
    r"\bself[- ]harm\b.{0,30}\b(method|how)\b",
]

PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"\+?\d[\d\s().-]{8,}\d"), "[phone]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[id-number]"),
    (re.compile(r"\b\d{1,5}\s+\w+\s+(street|st|avenue|ave|road|rd|lane|ln)\b", re.I), "[address]"),
]

MATURE_TERMS = ["gore", "graphic violence", "sexual", "suicide", "torture", "drunk", "explicit"]


def moderate_request(text: str) -> dict:
    t = (text or "").lower()
    for pat in BLOCKED_PATTERNS:
        if re.search(pat, t):
            return {"allowed": False, "reason": "This request asks for harmful instructions, which PODSAGE does not create."}
    if len(t.strip()) < 2:
        return {"allowed": False, "reason": "Please enter a topic."}
    return {"allowed": True, "reason": ""}


def sensitive_domain(topic: str, passages_text: str = "") -> str | None:
    t = topic.lower()
    scores = {d: _count(t, kws) for d, kws in SENSITIVE_DOMAINS.items()}
    best = max(scores, key=scores.get)
    if scores[best] > 0:
        return best
    if passages_text:
        lp = passages_text.lower()
        scores = {d: _count(lp, kws) for d, kws in SENSITIVE_DOMAINS.items()}
        best = max(scores, key=scores.get)
        if scores[best] >= 8:
            return best
    return None


def scrub_pii(text: str) -> tuple[str, int]:
    n = 0
    for pat, rep in PII_PATTERNS:
        text, k = pat.subn(rep, text)
        n += k
    return text, n


def age_check(text: str, age: int) -> list[str]:
    if age >= 16:
        return []
    t = text.lower()
    return [w for w in MATURE_TERMS if w in t]


def disclaimer(domain: str | None) -> str:
    if not domain:
        return ""
    return {
        "medical": "Educational content only — not medical advice. Talk to a qualified health professional about your own situation.",
        "legal": "Educational content only — not legal advice. Laws differ by place; consult a qualified professional.",
        "financial": "Educational content only — not financial advice. Consider your own circumstances or a licensed adviser.",
        "safety": "Educational content only. In an emergency, contact local emergency services.",
    }[domain]


def factual_support_report(text: str, claims: list[dict], passages: list[dict], key_terms: list[str],
                           fictional: list[str] | None = None) -> dict:
    """Heuristic claim-level audit of generated (often paraphrased, narrative) text.

    Only a sentence's *domain* terms are checked — narrative words are ignored:
      D = sentence terms attested in the evidence (claims, key terms, passages)
      U = long technical-looking terms that appear nowhere in the evidence
    A sentence is factual-looking when it carries several domain terms. It is
    supported when its domain terms co-occur in a single claim or passage and it
    introduces no unattested technical terms. Long sentences without any domain
    terms are seductive-detail candidates.
    """
    units = [c["text"] for c in claims] + [p["text"] for p in passages]
    unit_sets = [term_set(u) for u in units]
    vocab: set[str] = set().union(*unit_sets) if unit_sets else set()
    for kt in key_terms:
        vocab |= term_set(kt)
    fiction_terms: set[str] = set()
    for f in fictional or []:
        fiction_terms |= term_set(f)
    rows = []
    for s in sentences(text):
        ts = term_set(s) - fiction_terms
        d = ts & vocab
        u = {t for t in ts - vocab if len(t) >= 8 and syllables(t) >= 3 and not t.isdigit()}
        factual_like = len(d) >= 3 or (len(d) >= 2 and bool(u))
        best = max((len(d & us) / len(d) for us in unit_sets), default=0.0) if d else 0.0
        best *= max(0.0, 1 - 0.25 * len(u))
        rows.append({"sentence": s, "factual_like": factual_like, "support": round(best, 2), "domain_terms": len(d),
                     "unattested": sorted(u), "words": len(s.split())})
    factual = [r for r in rows if r["factual_like"]]
    unsupported = [r for r in factual if r["support"] < 0.6]
    irrelevant = [r for r in rows if r["domain_terms"] <= 1 and r["words"] >= 14]
    covered = sum(1 for c in claims if support(c["text"], text) >= 0.5)
    return {
        "sentences": len(rows),
        "factual_sentences": len(factual),
        "unsupported_sentences": [r["sentence"] for r in unsupported][:6],
        "unattested_terms": sorted({t for r in rows for t in r["unattested"]})[:10],
        "unsupported_rate": round(len(unsupported) / max(1, len(factual)), 3),
        "seductive_detail_candidates": [r["sentence"] for r in irrelevant][:4],
        "seductive_detail_rate": round(len(irrelevant) / max(1, len(rows)), 3),
        "claim_coverage": round(covered / max(1, len(claims)), 3),
    }
