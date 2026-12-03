"""Small, dependency-free text utilities: tokenisation, lexical support,
readability and redundancy measures used by grounding and evaluation."""
from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = set(
    """a an the and or but if then so of to in on at by for with from as is are was were be been being it its
    this that these those there their they them he she his her we you your i me my our us not no do does did can
    could will would should may might must have has had into than too very also about over under more most such
    which who whom whose what when where why how all any each few other some only own same just both because
    while during through out up down off again further once here s t don now one two get gets got like make
    makes made let lets really well yes okay oh right going go goes way thing things lot much many even still""".split()
)

_WORD = re.compile(r"[A-Za-z][A-Za-z\-']*|\d+(?:\.\d+)?")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[\"'A-Z0-9(])")


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text or "")]


def stem(w: str) -> str:
    for suf in ("ational", "ations", "ation", "ingly", "ings", "ing", "ies", "edly", "ed", "es", "ly", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            if suf == "ies":
                return w[: -len(suf)] + "y"
            return w[: -len(suf)]
    return w


def content_terms(text: str) -> list[str]:
    return [stem(w) for w in words(text) if w not in STOPWORDS and len(w) > 2 or w.isdigit()]


def term_set(text: str) -> set[str]:
    return set(content_terms(text))


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text or ""))


def support(claim: str, passage: str, check_numbers: bool = True) -> float:
    """Fraction of the claim's content terms found in the passage. Numbers
    in the claim must appear in the passage or support is heavily penalised."""
    c = term_set(claim)
    if not c:
        return 0.0
    p = term_set(passage)
    score = len(c & p) / len(c)
    missing_nums = numbers(claim) - numbers(passage) if check_numbers else set()
    if missing_nums:
        score *= 0.4
    return round(score, 3)


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    return [s.strip() for s in _SENT.split(text) if s.strip()]


def syllables(word: str) -> int:
    w = word.lower()
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def readability(text: str) -> dict:
    sents = sentences(text) or [text]
    ws = [w for w in _WORD.findall(text or "") if not w[0].isdigit()]
    n_w = max(1, len(ws))
    n_s = max(1, len(sents))
    syl = sum(syllables(w) for w in ws)
    fk_grade = 0.39 * (n_w / n_s) + 11.8 * (syl / n_w) - 15.59
    ease = 206.835 - 1.015 * (n_w / n_s) - 84.6 * (syl / n_w)
    long_words = sum(1 for w in ws if syllables(w) >= 3) / n_w
    return {
        "fk_grade": round(fk_grade, 2),
        "flesch_ease": round(ease, 1),
        "words": len(ws),
        "sentences": n_s,
        "avg_sentence_len": round(n_w / n_s, 2),
        "avg_word_len": round(sum(len(w) for w in ws) / n_w, 2),
        "polysyllable_ratio": round(long_words, 3),
    }


def redundancy(text: str, n: int = 3) -> float:
    """Share of word n-grams that are repeats (0 = no repetition)."""
    ws = content_terms(text)
    grams = [tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)]
    if not grams:
        return 0.0
    c = Counter(grams)
    return round(sum(v - 1 for v in c.values() if v > 1) / len(grams), 3)


def slugify(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-")
    return s[:60] or "concept"


def dedupe(items: list[str], threshold: float = 0.55) -> list[str]:
    out: list[str] = []
    sets: list[set] = []
    for it in items:
        it = (it or "").strip()
        if not it:
            continue
        ts = term_set(it)
        if any(jaccard(ts, s) >= threshold for s in sets):
            continue
        out.append(it)
        sets.append(ts)
    return out


def truncate_words(text: str, n: int) -> str:
    ws = (text or "").split()
    return " ".join(ws[:n]) + ("…" if len(ws) > n else "")


def chunk_words(text: str, size: int = 110) -> list[str]:
    """Paragraph-aware chunking into ~size-word passages that start and end on sentence
    boundaries; consecutive chunks overlap by one sentence."""
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?==)", text or "") if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    n = 0
    for p in paras:
        if p.startswith("=") or len(p.split()) < 4:  # section headings
            continue
        for s in sentences(p):
            buf.append(s)
            n += len(s.split())
            if n >= size:
                chunks.append(" ".join(buf))
                last = buf[-1]
                buf, n = ([last], len(last.split())) if len(last.split()) < size / 3 else ([], 0)
        if n > size * 0.6:
            chunks.append(" ".join(buf))
            buf, n = [], 0
    if n > 15:
        chunks.append(" ".join(buf))
    return chunks


_LATEX_CMD = re.compile(r"\\(?:text|mathrm|mathbf|textbf|mathit|operatorname)\{([^}]*)\}")
_CITE_TAG = re.compile(r"\s*(?<![A-Za-z0-9_])[\[(](?:P|passage\s*|claim\s*)?\d+(?:\s*[,;&]\s*(?:P|passage\s*|claim\s*)?\d+)*[\])]", re.I)
_LABEL_TAG = re.compile(r"\s*\[(?:[A-Z][\w'’-]*)(?:[ /:&-]+[\w'’.-]+){0,5}\]")


def clean_llm_text(s: str) -> str:
    """Normalise model output for display and TTS: strip LaTeX, markdown emphasis,
    passage-citation tags like (P5) and bracketed narrative labels like [Kitchen Analogy]."""
    if not s or not isinstance(s, str):
        return s
    s = s.replace("\t" + "ext{", "\\text{")  # JSON "\text" decoded as TAB + "ext"
    if "$" in s or "\\" in s:
        s = _LATEX_CMD.sub(r"\1", s)
        s = re.sub(r"\\(?:rightarrow|to|longrightarrow)", "→", s)
        s = re.sub(r"_\{([^}]*)\}|_(\w)", r"\1\2", s)
        s = re.sub(r"\^\{([^}]*)\}|\^(\w)", r"\1\2", s)
        s = re.sub(r"\\[a-zA-Z]+", "", s).replace("$", "").replace("{", "").replace("}", "")
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"\1", s)
    s = _CITE_TAG.sub("", s)
    s = _LABEL_TAG.sub("", s)
    s = re.sub(r"[ \t]+([.,;:!?])", r"\1", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def deep_clean(obj):
    if isinstance(obj, str):
        return clean_llm_text(obj)
    if isinstance(obj, list):
        return [deep_clean(x) for x in obj]
    if isinstance(obj, dict):
        return {k: deep_clean(v) for k, v in obj.items()}
    return obj


def bm25_idf(n_docs: int, df: int) -> float:
    return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))


_CONCEPT_PREFIX = re.compile(
    r"^(a |an |the )?((basic|general|some|prior|simple|elementary|fundamental) )?(understanding|knowledge|familiarity|"
    r"awareness|idea|concept|notion)s?( of| with| that| about)?\s+((what|how|why) )?((a|an|the) )?", re.I)


def concept_name(s: str) -> str:
    """Normalise a council-proposed prerequisite/related concept into a short concept name."""
    s = re.sub(r"\([^)]*\)", "", s or "")
    s = _CONCEPT_PREFIX.sub("", s.strip())
    s = re.sub(r"^(how|what|why)\s+", "", s, flags=re.I)
    s = re.split(r"[.;:]| such as | e\.g\.", s)[0]
    s = re.sub(r"\s+(is|are|works?|means|happens)$", "", s.strip(" ,'\"-"), flags=re.I)
    ws = s.split()
    return " ".join(ws[:5]) if ws else ""
