from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="StayBuddy private roommate matcher", version="3.0")


class MatchRequest(BaseModel):
    subject: dict[str, Any]
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    limit: int = 10


@app.get("/health")
def health():
    return {"status": "healthy", "service": "roommate-matcher", "sample_data": False}


@app.post("/match")
def match(request: MatchRequest):
    keys = ("university", "department", "study_preference", "food_preference")
    requested = request.subject.get("roommate_preferences") or {}
    matches = []
    for candidate in request.candidates:
        signals = sum(
            1
            for key in keys
            if request.subject.get(key) not in (None, "")
            and candidate.get(key) not in (None, "")
            and str(request.subject[key]).strip().casefold()
            == str(candidate[key]).strip().casefold()
        )
        candidate_preferences = candidate.get("roommate_preferences") or candidate
        # The student-facing search fields are preferences, not sensitive
        # identity claims. Compare opted-in candidates' preferences and
        # university against those requested by this student.
        preference_checks = (
            ("culture_preference", candidate_preferences.get("culture_preference")),
            ("university_preference", candidate.get("university")),
        )
        signals += sum(
            1
            for key, candidate_value in preference_checks
            if requested.get(key) not in (None, "")
            and candidate_value not in (None, "")
            and str(requested[key]).strip().casefold()
            == str(candidate_value).strip().casefold()
        )
        matches.append({"user_id": candidate["user_id"], "compatibility_signals": signals})
    matches.sort(key=lambda item: (-item["compatibility_signals"], item["user_id"]))
    return {"suggestions_only": True, "matches": matches[: max(1, min(request.limit, 20))]}
