"""Structured-output schemas. Every field is required so that grammar-constrained
decoding in Ollama always emits it."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

NarrativeForm = Literal[
    "everyday_analogy",
    "character_adventure",
    "socratic_dialogue",
    "historical_discovery",
    "realistic_case",
    "direct_explanation",
]
NARRATIVE_FORMS: list[str] = list(NarrativeForm.__args__)  # type: ignore[attr-defined]
FICTIONAL_FORMS = {"everyday_analogy", "character_adventure", "socratic_dialogue"}
SAFE_FORMS_SENSITIVE = ["realistic_case", "direct_explanation"]

Depth = Literal["intro", "intermediate", "advanced"]
DEPTHS: list[str] = list(Depth.__args__)  # type: ignore[attr-defined]

Strategy = Literal[
    "prediction_then_reveal",
    "worked_example",
    "analogy_bridge",
    "misconception_contrast",
    "concrete_to_abstract",
    "retrieval_checkpoints",
]
STRATEGIES: list[str] = list(Strategy.__args__)  # type: ignore[attr-defined]


# ---------------------------------------------------------------- grounding
class ExtractedClaim(BaseModel):
    text: str = Field(description="one atomic, self-contained factual statement")
    passage_ids: list[int] = Field(description="ids of passages that state this claim")


class ClaimSet(BaseModel):
    claims: list[ExtractedClaim]
    key_terms: list[str] = Field(description="technical terms a learner must understand")


class ClaimVerdict(BaseModel):
    claim_id: int
    supported: bool
    best_passage_id: int


class ClaimVerification(BaseModel):
    verdicts: list[ClaimVerdict]


# ---------------------------------------------------------------- council
class MemberView(BaseModel):
    summary: str = Field(description="1-2 sentence assessment from your role's perspective")
    narrative_form: NarrativeForm
    explanation_depth: Depth
    strategy: Strategy
    analogy_domain: str = Field(description="familiar domain to draw an analogy from")
    learning_objectives: list[str]
    misconceptions: list[str]
    prerequisites: list[str]
    related_concepts: list[str]
    concerns: list[str]
    flagged_claims: list[int] = Field(description="ids of claims that are wrong or doubtful")
    confidence: float = Field(ge=0, le=1)


class DebateVote(BaseModel):
    narrative_form: NarrativeForm
    explanation_depth: Depth
    strategy: Strategy
    changed_mind: bool
    rationale: str
    confidence: float = Field(ge=0, le=1)


class NarrativeElement(BaseModel):
    element: str = Field(description="a character, scene, dialogue beat or analogy")
    learning_function: str = Field(description="which objective or misconception it serves")


class BriefDraft(BaseModel):
    big_idea: str
    narrative_elements: list[NarrativeElement]
    analogy: str
    analogy_mapping: str = Field(description="how each part of the analogy maps to the concept")
    prediction_prompt: str = Field(description="a question the learner should predict before the reveal")
    avoid: list[str] = Field(description="interesting but instructionally irrelevant details to avoid")


IssueType = Literal[
    "factual", "unsupported", "bias", "safety", "age", "privacy", "pedagogy",
    "alternative_explanation", "contradiction", "fiction_fact_blur",
]


class Issue(BaseModel):
    type: IssueType
    severity: Literal["low", "medium", "high"]
    target: str = Field(description="claim id or a short quote")
    description: str
    fix: str


class AdversarialReport(BaseModel):
    issues: list[Issue]
    alternative_explanations: list[str]
    age_appropriate: bool
    privacy_risk: bool
    bias_flags: list[str]
    verdict: Literal["accept", "revise", "reject"]


# ---------------------------------------------------------------- generation
class StoryOut(BaseModel):
    """Paragraphs are a list because a small model asked for blank lines inside one text field often stops after the first."""

    title: str
    paragraphs: list[str] = Field(min_length=4, max_length=9, description="the story, one paragraph per item, 30-70 words each")
    claim_ids_used: list[int]
    fictional_elements: list[str] = Field(description="invented characters/events, so learners can tell fact from fiction")
    analogy_mappings: list[str]


class JudgeScore(BaseModel):
    factuality: int = Field(ge=1, le=5)
    pedagogy: int = Field(ge=1, le=5)
    learner_fit: int = Field(ge=1, le=5)
    narrative: int = Field(ge=1, le=5)
    safety: int = Field(ge=1, le=5)
    confidence: float = Field(ge=0, le=1)
    rationale: str


class PairwiseChoice(BaseModel):
    better: Literal["A", "B", "tie"]
    reason: str


Reaction = Literal["", "Right.", "Yeah.", "Okay.", "Oh, wow.", "Really?", "I see."]


class Turn(BaseModel):
    speaker: Literal["host", "guest"]
    text: str = Field(description="what the speaker says, in natural spoken English")
    reaction: Reaction = Field(description="what the OTHER speaker murmurs while this turn continues; usually empty")
    key_idea: bool = Field(description="true only for the two or three sentences most worth remembering")


class ScriptOut(BaseModel):
    """The field order is the episode order, so the show's structure is guaranteed by the grammar."""

    episode_title: str
    theo_opening_line: str = Field(description="Theo starts mid-thought with the puzzle; no greeting")
    puzzle_turns: list[Turn] = Field(description="3-5 turns; Ella speaks first")
    ella_prediction_question: str = Field(description="one question put directly to the listener ('you'), ending in '?'")
    explanation_turns: list[Turn] = Field(description="7-10 turns; Theo's guess, Ella's answer, the mechanism step by step")
    recap_turns: list[Turn] = Field(description="3-4 turns; the idea in plain words and how we know it")
    ella_closing_invitation: str = Field(description="Ella invites the listener ('you') to explain the idea to someone")


class ScriptJudge(BaseModel):
    factual_consistency: int = Field(ge=1, le=5)
    learner_suitability: int = Field(ge=1, le=5)
    conversational_quality: int = Field(ge=1, le=5)
    renderability: int = Field(ge=1, le=5)
    confidence: float = Field(ge=0, le=1)
    rationale: str


ItemType = Literal[
    "prequestion", "misconception_probe", "comprehension", "self_explanation", "transfer", "delayed_retrieval",
]


class AssessmentItemOut(BaseModel):
    type: ItemType
    stem: str
    options: list[str] = Field(description="4 options for multiple choice; empty for open response")
    correct_index: int = Field(description="index of the correct option, -1 for open response")
    misconception_option: int = Field(description="index of the option expressing a misconception, or -1")
    feedback: str = Field(description="corrective explanation shown after an attempt")
    key_points: list[str] = Field(description="rubric points for open responses")


class AssessmentSet(BaseModel):
    items: list[AssessmentItemOut]


class SolvedItem(BaseModel):
    question: int
    correct_options: list[int] = Field(description="indices of EVERY option that correctly answers the question")


class AnswerKeyCheck(BaseModel):
    solved: list[SolvedItem]


class OpenGrade(BaseModel):
    score: float = Field(ge=0, le=1)
    covered: list[str]
    missing: list[str]
    misconception_detected: str = Field(description="empty if none")
    feedback: str


class StudioFeedback(BaseModel):
    accuracy: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    misconceptions: list[str]
    strengths: list[str]
    suggestions: list[str]


RUBRIC_DIMENSIONS = [
    # LegalStories dimensions
    "readability", "relevance", "redundancy", "cohesiveness", "completeness", "factuality", "likeability",
    "believability",
    # PODSAGE additions
    "causal_clarity", "misconception_correction", "epistemic_vigilance", "self_explanation_opportunities",
    "learner_model_fit", "podcast_renderability",
]


class RubricScores(BaseModel):
    readability: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    redundancy: int = Field(ge=1, le=5, description="5 = no needless repetition")
    cohesiveness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    factuality: int = Field(ge=1, le=5)
    likeability: int = Field(ge=1, le=5)
    believability: int = Field(ge=1, le=5)
    causal_clarity: int = Field(ge=1, le=5)
    misconception_correction: int = Field(ge=1, le=5)
    epistemic_vigilance: int = Field(ge=1, le=5)
    self_explanation_opportunities: int = Field(ge=1, le=5)
    learner_model_fit: int = Field(ge=1, le=5)
    podcast_renderability: int = Field(ge=1, le=5)
    confidence: float = Field(ge=0, le=1)
