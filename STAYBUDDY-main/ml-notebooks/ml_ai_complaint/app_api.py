"""
StayBuddy — AI Complaint Categorization Server
===============================================
SEPARATE from the main AI recommendation server.

Run with:
  cd STAYBUDDY-main/ml-notebooks/ml_ai_complaint
  pip install -r requirements.txt
  python app_api.py

Runs on: http://127.0.0.1:8001
The StayBuddy Node backend calls: POST http://127.0.0.1:8001/categorize
"""

import os
import re
import json
import csv
import joblib
import numpy as np
from scipy.sparse import hstack

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _preprocess_for_model(text: str) -> str:
    """The exact text normalization used by training and inference."""
    text = str(text).lower().strip()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    expansions = {
        'wifi': 'wifi internet connection',
        'internet': 'internet wifi connection',
        'warden': 'warden staff management',
        'cctv': 'cctv camera security surveillance',
        'stolen': 'stolen theft missing',
        'cockroach': 'cockroach pest insect',
        'smell': 'smell odor dirty unhygienic',
        'ac': 'air conditioning cooling',
    }
    for key, value in expansions.items():
        if f' {key} ' in f' {text} ':
            text = text.replace(key, value)
    return text

# ── Load Models ────────────────────────────────────────────────────────────────
print("Loading Complaint AI models...")

try:
    model     = joblib.load(os.path.join(BASE_DIR, 'complaint_model.pkl'))
    word_vec  = joblib.load(os.path.join(BASE_DIR, 'complaint_word_vec.pkl'))
    char_vec  = joblib.load(os.path.join(BASE_DIR, 'complaint_char_vec.pkl'))
    label_enc = joblib.load(os.path.join(BASE_DIR, 'complaint_label_enc.pkl'))
    pri_model = joblib.load(os.path.join(BASE_DIR, 'complaint_priority_model.pkl'))
    pri_vec   = joblib.load(os.path.join(BASE_DIR, 'complaint_priority_vec.pkl'))

    with open(os.path.join(BASE_DIR, 'complaint_model_meta.json')) as f:
        meta = json.load(f)

    with open(os.path.join(BASE_DIR, 'complaints.csv'), newline='', encoding='utf-8') as f:
        training_examples = list(csv.DictReader(f))
    training_word_matrix = word_vec.transform([
        _preprocess_for_model(row.get('complaint_text', '')) for row in training_examples
    ])

    MODEL_READY = True
    print(f"✅ Complaint AI loaded")
    print(f"   Model     : {meta.get('model', 'Logistic Regression')}")
    print("   Validation: synthetic/demo holdout only — not a production accuracy claim")
    print(f"   Categories: {len(meta['categories'])}")

except Exception as e:
    MODEL_READY = False
    print(f"❌ Failed to load models: {e}")
    print("   Make sure all .pkl files are in the same folder as this script.")
    print("   Run train_complaint_model.py first if .pkl files are missing.")


# ── Text Preprocessing ─────────────────────────────────────────────────────────
def preprocess(text: str) -> str:
    return _preprocess_for_model(text)


def nearest_labelled_example(text: str, category: str):
    """Return the closest CSV example that has the model's predicted category."""
    matching_indices = [
        index for index, row in enumerate(training_examples)
        if row.get('category') == category
    ]
    if not matching_indices:
        return None

    input_vector = word_vec.transform([preprocess(text)])
    similarities = (training_word_matrix[matching_indices] @ input_vector.T).toarray().ravel()
    best_position = int(similarities.argmax())
    return training_examples[matching_indices[best_position]]


def conservative_priority(text: str, category: str, confidence: float) -> tuple[str, str]:
    """Prioritize safety over a weak learned severity model.

    The current labelled priority set is too small to safely automate severity.
    Normal issues are therefore medium by default; urgent language and security
    issues are escalated and must still be reviewed by a person.
    """
    value = str(text).lower()
    if re.search(r'\b(fire|smoke|gas leak|gas (?:is )?leaking|leaking gas|cylinder gas|electric shock|sparking|flood|assault|harass|rape|violence|threat(?:en(?:ed|ing)?)?|suicid|self.?harm|medical emergency|unconscious|weapon)\b', value):
        return 'Urgent', 'safety_rule'
    if category == 'Safety/Security':
        return 'High', 'safety_rule'
    return 'Medium', 'conservative_default'


def guarded_subcategory(text: str, category: str, predicted: str) -> str:
    """Use clear domain terms when nearest-example matching is misleading."""
    value = str(text).lower()
    if category == 'Maintenance':
        if re.search(r'water|leak|hot water|bath|washroom|geyser', value):
            return 'Plumbing'
        if re.search(r'door|window', value):
            return 'Door/Window'
        if re.search(r'\bac\b|air conditioning', value):
            return 'AC'
        if re.search(r'fan|light|socket|electric', value):
            return 'Other Maintenance'
    if category == 'Food Quality':
        if re.search(r'raw|uncooked|undercooked|taste|rice|chapati|bread', value):
            return 'Taste'
        if re.search(r'spoil|stale|rotten|poison|smell', value):
            return 'Spoilage/Poisoning'
        if re.search(r'hygiene|dirty|hair|clean', value):
            return 'Hygiene'
    return predicted


def domain_rule(text: str):
    """Handle clear hostel phrases before the small statistical model guesses."""
    value = str(text).lower()
    rules = [
        (r'\b(gas leak|gas (?:is )?leaking|leaking gas|cylinder gas)\b',
         'Safety/Security', 'Emergency', 'Urgent', 'Move away from the area immediately, avoid switches or flames, and contact emergency services and hostel management.'),
        (r'\b(threatened|threatening|threat)\b',
         'Safety/Security', 'Emergency', 'Urgent', 'Ensure the resident is safe and escalate the threat to the owner immediately for investigation.'),
        (r'\b(smokes|smoking|smoker|cigarette|cigarettes)\b',
         'Safety/Security', 'Safety Policy Violation', 'High', 'Verify the report, address the smoking policy violation, and check for any immediate fire-safety risk.'),
        (r'\b(fan|ceiling fan)\b.*\b(not working|not work|broken)\b|\b(not working|broken)\b.*\bfan\b',
         'Maintenance', 'Other Maintenance', 'Medium', 'Assign maintenance staff to inspect and repair the fan.'),
        (r'\b(hot water|geyser)\b.*\b(no|not|unavailable|broken)\b|\bno hot water\b',
         'Maintenance', 'Plumbing', 'Medium', 'Inspect the geyser and hot-water supply; arrange repair as soon as possible.'),
        (r'\b(bang|banging|knock|knocking)\b.{0,50}\bdoor\b|\bdoor\b.{0,50}\b(bang|banging|knock|knocking)\b',
         'Safety/Security', 'Unauthorized Entry', 'High', 'Check CCTV and ask security to investigate the door-banging incident.'),
        (r'\b(rice|food|meal)\b.{0,50}\b(uncooked|undercooked|raw)\b|\b(uncooked|undercooked|raw)\b.{0,50}\b(rice|food|meal)\b',
         'Food Quality', 'Taste', 'Medium', 'Inspect the meal immediately and ask the kitchen to serve properly cooked food.'),
        (r'\b(noise|noisy|loud music|shouting)\b',
         'Noise/Disturbance', 'Night Noise', 'Medium', 'Warn the noisy party and enforce quiet hours.'),
    ]
    for pattern, category, subcategory, priority, suggestion in rules:
        if re.search(pattern, value):
            return {
                'category': category,
                'subcategory': subcategory,
                'priority': priority,
                'suggestion': suggestion,
                'confidence': 0.85,
                'priority_source': 'domain_rule',
            }
    return None


# ── Prediction ─────────────────────────────────────────────────────────────────
def predict(text: str) -> dict:
    rule = domain_rule(text)
    if rule:
        return {
            **rule,
            'all_suggestions': [rule['suggestion']],
            'top3_categories': [{'category': rule['category'], 'confidence': rule['confidence']}],
        }
    t  = preprocess(text)
    xw = word_vec.transform([t])
    xc = char_vec.transform([t])
    xv = hstack([xw, xc])

    # Category
    pred  = model.predict(xv)[0]
    proba = model.predict_proba(xv)[0]
    cat   = label_enc.inverse_transform([pred])[0]
    conf  = round(float(proba.max()), 3)

    # Top 3 categories
    top3 = [
        {
            'category':   label_enc.classes_[i],
            'confidence': round(float(proba[i]), 3)
        }
        for i in proba.argsort()[-3:][::-1]
    ]

    priority, priority_source = conservative_priority(text, cat, conf)

    # Use category defaults only when there is no similar labelled example.
    suggestions   = meta['suggestions'].get(cat, ['Review and respond within 48 hours.'])
    subcategories = meta['subcategories'].get(cat, ['General'])
    closest_example = nearest_labelled_example(text, cat)

    # Pick most relevant suggestion
    best_sug = suggestions[0]
    for s in suggestions:
        if any(w in t for w in s.lower().split()[:3]):
            best_sug = s
            break

    if closest_example:
        subcategory = closest_example.get('subcategory') or (subcategories[0] if subcategories else 'General')
        best_sug = closest_example.get('ai_suggestion') or best_sug
    else:
        subcategory = subcategories[0] if subcategories else 'General'
    subcategory = guarded_subcategory(text, cat, subcategory)

    return {
        'category':        cat,
        'subcategory':     subcategory,
        'priority':        priority,
        'priority_source': priority_source,
        'confidence':      conf,
        'suggestion':      best_sug,
        'all_suggestions': suggestions,
        'top3_categories': top3,
    }


# ── FastAPI App ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="StayBuddy Complaint AI",
    description="AI-powered complaint categorization and suggestion engine",
    version="1.0"
)

# Keep development simple, while allowing deployment to restrict browser access.
# Set AI_ALLOWED_ORIGINS to a comma-separated list in production.
allowed_origins = [origin.strip() for origin in os.getenv('AI_ALLOWED_ORIGINS', '').split(',') if origin.strip()]
if not allowed_origins:
    allowed_origins = ['*']

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request Models ─────────────────────────────────────────────────────────────
class CategorizeRequest(BaseModel):
    text: str

class PatternRequest(BaseModel):
    complaints: list = []


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "service":    "StayBuddy Complaint AI",
        "status":     "running" if MODEL_READY else "model not loaded",
        "validation_note": meta.get('accuracy_note', 'Do not treat the model score as a production accuracy claim.'),
        "categories": meta['categories'] if MODEL_READY else [],
        "endpoints":  ["/categorize", "/pattern", "/health"]
    }


@app.get("/health")
def health():
    if not MODEL_READY:
        raise HTTPException(status_code=503, detail="Complaint model is not loaded")
    return {
        "status":      "ok" if MODEL_READY else "error",
        "model_ready": MODEL_READY,
        "validation_score": meta.get('held_out_accuracy') if MODEL_READY else None,
        "validation_note": meta.get('accuracy_note', 'Do not treat the model score as a production accuracy claim.'),
        "model_type":  meta.get('model', '') if MODEL_READY else '',
        "n_categories": len(meta['categories']) if MODEL_READY else 0,
    }


@app.post("/categorize")
def categorize(req: CategorizeRequest):
    """
    Categorize a complaint text using the trained ML model.

    Returns:
    - category: Main complaint category
    - subcategory: Specific subcategory
    - priority: High / Medium / Low
    - confidence: Model confidence (0-1)
    - suggestion: AI-suggested action
    - all_suggestions: All suggestions for this category
    - top3_categories: Top 3 predicted categories with confidence
    """
    if not MODEL_READY:
        return {
            "success": False,
            "error": "Model not loaded. Make sure .pkl files are in the same folder."
        }
    if not req.text or not req.text.strip():
        return {
            "success": False,
            "error": "Please provide complaint text."
        }
    if len(req.text.strip()) > 4000:
        return {"success": False, "error": "Complaint text must be 4000 characters or fewer."}
    try:
        result = predict(req.text.strip())
        return {"success": True, "model_version": meta.get("model", "complaint-model"), **result}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/pattern")
def pattern(req: PatternRequest):
    """
    Detect patterns in a list of complaints.
    Returns alert if any category appears 3+ times.

    Input: list of {"category": "...", "text": "..."}
    """
    try:
        from collections import Counter
        cats   = Counter(c.get("category", "Other") for c in req.complaints)
        alerts = []

        for cat, count in cats.items():
            if count >= 3:
                sug = (meta['suggestions'].get(cat, ['Review this issue systematically.'])[0]
                       if MODEL_READY else 'Review this issue systematically.')
                alerts.append({
                    "category": cat,
                    "count":    count,
                    "severity": "High" if count >= 5 else "Medium",
                    "message":  f"{count} '{cat}' complaints — possible systemic issue",
                    "suggestion": sug,
                })

        alerts.sort(key=lambda x: -x['count'])
        return {
            "success": True,
            "total_complaints": len(req.complaints),
            "patterns_found":   len(alerts),
            "alerts":           alerts,
        }
    except Exception as e:
        return {"success": False, "error": str(e), "alerts": []}


@app.post("/batch")
def batch_categorize(complaints: list):
    """
    Categorize multiple complaints at once.
    Input: ["complaint text 1", "complaint text 2", ...]
    """
    if not MODEL_READY:
        return {"success": False, "error": "Model not loaded."}
    try:
        results = []
        for text in complaints:
            r = predict(str(text))
            results.append({"text": text, **r})
        return {"success": True, "count": len(results), "results": results}
    except Exception as e:
        return {"success": False, "error": str(e)}


if __name__ == "__main__":
    print()
    print("=" * 55)
    print("  StayBuddy Complaint AI Server")
    print("  Running on: http://127.0.0.1:8001")
    print("  Docs:       http://127.0.0.1:8001/docs")
    print()
    print("  StayBuddy backend calls:")
    print("    POST http://127.0.0.1:8001/categorize")
    print("    POST http://127.0.0.1:8001/pattern")
    print("=" * 55)
    print()
    uvicorn.run(app, host=os.getenv('AI_HOST', '127.0.0.1'), port=int(os.getenv('AI_PORT', '8001')), reload=False)
