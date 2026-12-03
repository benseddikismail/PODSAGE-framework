"""Demo learners. Profiles describe context, interests and accessibility needs —
never fixed visual/auditory/kinesthetic learning styles."""
from __future__ import annotations

DEMO_LEARNERS = {
    "maya": {
        "profile": {"name": "Maya (11, curious novice)", "age": 11, "reading_grade": 5, "interests": ["football", "baking"],
                    "accessibility": [], "time_budget_min": 10, "desired_challenge": "gentle",
                    "prefs": {"podcast_speed": 1.0, "humor": True}},
        "consent": {"store_behavior": 1, "store_content": 1, "leaderboard": 1},
    },
    "leo": {
        "profile": {"name": "Leo (16, gamer)", "age": 16, "reading_grade": 10, "interests": ["video games", "space"],
                    "accessibility": [], "time_budget_min": 15, "desired_challenge": "balanced",
                    "prefs": {"podcast_speed": 1.05, "humor": True}},
        "consent": {"store_behavior": 1, "store_content": 1, "leaderboard": 1},
    },
    "ana": {
        "profile": {"name": "Ana (34, engineer)", "age": 34, "reading_grade": 14, "interests": ["engineering", "cycling"],
                    "accessibility": [], "time_budget_min": 20, "desired_challenge": "stretch",
                    "prefs": {"podcast_speed": 1.1, "humor": False}},
        "consent": {"store_behavior": 1, "store_content": 1, "leaderboard": 0},
    },
    "sam": {
        "profile": {"name": "Sam (20, dyslexia + slower speech)", "age": 20, "reading_grade": 8,
                    "interests": ["music", "gardening"], "accessibility": ["slower_speech", "transcript", "dyslexia_friendly"],
                    "time_budget_min": 5, "desired_challenge": "balanced", "prefs": {"podcast_speed": 0.95, "humor": True}},
        "consent": {"store_behavior": 1, "store_content": 1, "leaderboard": 0},
    },
}


def seed_learners(rt) -> None:
    for lid, d in DEMO_LEARNERS.items():
        if not rt.db.get_learner(lid):
            rt.learner.create_learner(lid, d["profile"], d["consent"])
