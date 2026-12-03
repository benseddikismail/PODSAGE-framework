"""Runtime configuration for PODSAGE.

Everything is configured through environment variables (see .env.example) so the
framework stays independent of its underlying models and storage technologies.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


# Generation profiles trade quality for latency. Ollama on a laptop serves one
# request at a time unless OLLAMA_NUM_PARALLEL is raised, so the number of LLM
# calls is the main latency driver.
PROFILES: dict[str, dict] = {
    "fast": {
        "story_candidates": 2,
        "script_candidates": 1,
        "story_judges": 2,
        "script_judges": 1,
        "council_members": ["domain_expert", "pedagogy", "cognitive", "narrative"],
        "debate_rounds": 1,
        "max_story_regenerations": 1,
        "max_script_regenerations": 0,
        "max_claims": 7,
        "llm_claim_verification": False,
        "story_words": 300,
    },
    "full": {
        "story_candidates": 3,
        "script_candidates": 2,
        "story_judges": 3,
        "script_judges": 2,
        "council_members": ["domain_expert", "pedagogy", "cognitive", "narrative"],
        "debate_rounds": 1,
        "max_story_regenerations": 1,
        "max_script_regenerations": 1,
        "max_claims": 8,
        "llm_claim_verification": True,
        "story_words": 380,
    },
    # Used for spaced-review sessions: a short story in a new narrative context.
    "review": {
        "story_candidates": 1,
        "script_candidates": 1,
        "story_judges": 2,
        "script_judges": 1,
        "council_members": ["pedagogy", "narrative"],
        "debate_rounds": 0,
        "max_story_regenerations": 0,
        "max_script_regenerations": 0,
        "max_claims": 5,
        "llm_claim_verification": False,
        "story_words": 170,
    },
}


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("PODSAGE_DATA_DIR", str(ROOT / "data"))))
    # LLM: "ollama", "mock" (deterministic rule-based fallbacks, no model), or
    # "auto" (ollama if reachable and the model is pulled, otherwise mock).
    llm_backend: str = field(default_factory=lambda: _env("PODSAGE_LLM", "auto"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    default_model: str = field(default_factory=lambda: _env("PODSAGE_MODEL", "gemma4:e4b-it-q4_K_M"))
    num_ctx: int = field(default_factory=lambda: int(_env("PODSAGE_NUM_CTX", "8192")))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("PODSAGE_LLM_TIMEOUT", "180")))
    embed_model: str = field(default_factory=lambda: _env("PODSAGE_EMBED_MODEL", ""))
    profile: str = field(default_factory=lambda: _env("PODSAGE_PROFILE", "fast"))
    # TTS: "auto" (kokoro -> macOS say -> none), "kokoro", "say", "none"
    tts_backend: str = field(default_factory=lambda: _env("PODSAGE_TTS", "auto"))
    host_voice: str = field(default_factory=lambda: _env("PODSAGE_HOST_VOICE", "am_michael"))
    guest_voice: str = field(default_factory=lambda: _env("PODSAGE_GUEST_VOICE", "af_heart"))
    web_retrieval: bool = field(default_factory=lambda: _env_bool("PODSAGE_WEB", True))
    seed: int = field(default_factory=lambda: int(_env("PODSAGE_SEED", "7")))

    def model_for(self, role: str) -> str:
        """Role-specialised models: PODSAGE_MODEL_JUDGE=qwen3:4b etc."""
        return os.getenv(f"PODSAGE_MODEL_{role.upper()}", self.default_model)

    def profile_cfg(self, name: str | None = None) -> dict:
        return dict(PROFILES.get(name or self.profile, PROFILES["fast"]))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "podsage.db"

    @property
    def graph_dir(self) -> Path:
        return self.data_dir / "graphs"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.graph_dir, self.media_dir, self.corpus_dir, self.eval_dir):
            d.mkdir(parents=True, exist_ok=True)
