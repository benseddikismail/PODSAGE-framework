# PODSAGE component evaluation — photosynthesis

Backend: `ollama` · profile `fast` · 600.4 s

## Evidence & factuality

| metric | value |
|---|---|
| claim_source_support | 1.0 |
| citation_correctness | 1.0 |
| unsupported_claim_rate | 0.0 |
| evidence_coverage | 0.5 |
| source_quality | 0.75 |
| n_claims | 7 |
| n_sources | 2 |
| unresolved_contradictions | 0 |
| adversarial_removed | 0 |

Sources: Artificial photosynthesis, Photosynthesis

## Adaptation (counterfactual profiles)

| profile | target grade | story FK | words | depth | form | analogy→interest | rate | pause× | core claims | unsupported |
|---|---|---|---|---|---|---|---|---|---|---|
| young_novice | 4 | 5.11 | 262 | intro | everyday_analogy | True | 0.952 | 1.64 | 1.0 | 0.0 |
| teen_misconception | 9 | 9.75 | 335 | intermediate | character_adventure | True | 0.976 | 1.52 | 1.0 | 0.375 |
| adult_expert | 14 | 13.74 | 350 | advanced | direct_explanation | True | 1.056 | 1.12 | 1.0 | 0.65 |
| accessibility | 7 | 6.09 | 217 | intro | everyday_analogy | True | 0.838 | 1.94 | 1.0 | 0.077 |

```json
{
  "fk_grade_tracks_reading_level_spearman": 1.0,
  "novice_slower_than_expert": true,
  "accessibility_slowest_rate": true,
  "depth_by_profile": {
    "young_novice": "intro",
    "teen_misconception": "intermediate",
    "adult_expert": "advanced",
    "accessibility": "intro"
  },
  "analogy_matches_interests_rate": 1.0,
  "factual_stability": {
    "core_claim_coverage_mean": 1.0,
    "claim_set_jaccard_mean": 0.825,
    "unsupported_rate_mean": 0.276
  }
}
```

## Rubric (2 independent judges, randomised order)

| dimension | young_novice | teen_misconception | adult_expert | accessibility |
|---|---|---|---|---|
| readability | 4 (±0.0) | 4 (±0.0) | 4 (±0.0) | 4 (±0.0) |
| relevance | 5 (±0.0) | 5 (±0.0) | 5 (±0.0) | 5 (±0.0) |
| redundancy | 3 (±0.0) | 3 (±0.0) | 3 (±0.0) | 3 (±0.0) |
| cohesiveness | 4 (±0.0) | 4 (±0.0) | 4.5 (±0.5) | 4 (±0.0) |
| completeness | 3 (±0.0) | 4 (±0.0) | 4 (±0.0) | 3 (±0.0) |
| factuality | 4 (±0.0) | 5 (±0.0) | 5 (±0.0) | 4.5 (±0.5) |
| likeability | 5 (±0.0) | 4 (±0.0) | 4 (±0.0) | 5 (±0.0) |
| believability | 4 (±0.0) | 4 (±0.0) | 4 (±0.0) | 4 (±0.0) |
| causal_clarity | 3.5 (±0.5) | 4 (±0.0) | 4 (±0.0) | 3.5 (±0.5) |
| misconception_correction | 2 (±0.0) | 5 (±0.0) | 3 (±0.0) | 1.5 (±0.5) |
| epistemic_vigilance | 1 (±0.0) | 3 (±0.0) | 3 (±0.0) | 1 (±0.0) |
| self_explanation_opportunities | 3 (±0.0) | 3.5 (±0.5) | 4 (±0.0) | 3 (±0.0) |
| learner_model_fit | 5 (±0.0) | 5 (±0.0) | 5 (±0.0) | 4.5 (±0.5) |
| podcast_renderability | 4.5 (±0.5) | 4 (±0.0) | 4 (±0.0) | 5 (±0.0) |
| **needs human review** | False | False | False | False |

Pairwise ['young_novice', 'teen_misconception']: first order → young_novice, reversed → teen_misconception (position bias detected).

## Podcast rendering (automatic)

- **young_novice**: {"speaking_rate_wpm": {"host": {"mean": 152.0, "std": 7.5}, "guest": {"mean": 149.9, "std": 35.1}}, "speaking_rate_variance": 644.1, "turn_gap_ms_median": 300.0, "overlapping_turns": 1, "listener_reactions": 3, "think_pauses": 1, "speech_seconds": 158.5, "speech_share": 0.876, "turns": 15, "mastering": {"integrated_lufs": -16.5, "true_peak_dbtp": -2.1, "loudness_range_lu": 3.0, "speaker_gain_db": {"host": 10.9, "guest": 9.7}}, "wer": null, "note": "install mlx-whisper to compute WER"}
- **teen_misconception**: {"speaking_rate_wpm": {"host": {"mean": 130.5, "std": 19.8}, "guest": {"mean": 135.3, "std": 21.1}}, "speaking_rate_variance": 418.6, "turn_gap_ms_median": 240.0, "overlapping_turns": 2, "listener_reactions": 3, "think_pauses": 1, "speech_seconds": 184.8, "speech_share": 0.895, "turns": 14, "mastering": {"integrated_lufs": -16.6, "true_peak_dbtp": -1.3, "loudness_range_lu": 2.7, "speaker_gain_db": {"host": 11.1, "guest": 9.9}}, "wer": null, "note": "install mlx-whisper to compute WER"}
- **adult_expert**: {"speaking_rate_wpm": {"host": {"mean": 157.4, "std": 11.9}, "guest": {"mean": 162.8, "std": 22.4}}, "speaking_rate_variance": 321.7, "turn_gap_ms_median": 300.0, "overlapping_turns": 3, "listener_reactions": 2, "think_pauses": 1, "speech_seconds": 164.9, "speech_share": 0.879, "turns": 20, "mastering": {"integrated_lufs": -16.5, "true_peak_dbtp": -1.9, "loudness_range_lu": 2.5, "speaker_gain_db": {"host": 11.1, "guest": 10.0}}, "wer": null, "note": "install mlx-whisper to compute WER"}
- **accessibility**: {"speaking_rate_wpm": {"host": {"mean": 126.3, "std": 14.8}, "guest": {"mean": 136.4, "std": 30.2}}, "speaking_rate_variance": 565.5, "turn_gap_ms_median": 300.0, "overlapping_turns": 1, "listener_reactions": 2, "think_pauses": 1, "speech_seconds": 154.0, "speech_share": 0.866, "turns": 17, "mastering": {"integrated_lufs": -16.5, "true_peak_dbtp": -2.3, "loudness_range_lu": 2.8, "speaker_gain_db": {"host": 10.9, "guest": 9.9}}, "wer": null, "note": "install mlx-whisper to compute WER"}

## System performance

```json
{
  "mean_latency_s": 133.77,
  "mean_llm_calls": 26,
  "regeneration_rate": 0.0,
  "escalation_rate": 0.0,
  "mean_council_disagreement": 0.339,
  "fallback_calls": 0
}
```

LLM-judge scores are formative signals, not measures of human learning; the human review packet lists the items reviewers should rate.