import os
import re

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_REPO = "minuva/MiniLMv2-toxic-jigsaw-lite-onnx"
MODEL_FILES = ["model_optimized_quantized.onnx", "tokenizer.json"]

REVIEW_FROM = 35
REJECT_FROM = 70

_state = {"tried": False, "error": None, "tokenizer": None, "session": None, "input_names": None}


def ensure_model():
    """Downloads the AI model files (about 23 MB) if they are not present."""
    from huggingface_hub import hf_hub_download

    os.makedirs(MODEL_DIR, exist_ok=True)
    for name in MODEL_FILES:
        if not os.path.exists(os.path.join(MODEL_DIR, name)):
            hf_hub_download(repo_id=MODEL_REPO, filename=name, local_dir=MODEL_DIR)
            print("Downloaded", name)


def load_model():
    if _state["tried"]:
        return _state["session"] is not None
    _state["tried"] = True
    try:
        ensure_model()
        from onnxruntime import InferenceSession
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
        tokenizer.enable_padding()
        tokenizer.enable_truncation(max_length=128)
        session = InferenceSession(
            os.path.join(MODEL_DIR, "model_optimized_quantized.onnx"),
            providers=["CPUExecutionProvider"],
        )
        _state["tokenizer"] = tokenizer
        _state["session"] = session
        _state["input_names"] = [item.name for item in session.get_inputs()]
    except Exception as error:
        _state["error"] = str(error)
        print("AI model could not be loaded:", error)
    return _state["session"] is not None


def ai_scores(texts):
    """Returns a toxicity probability (0 to 1) for each text, or None if the model is unavailable."""
    if not texts or not load_model():
        return [None] * len(texts)
    scores = []
    try:
        for start in range(0, len(texts), 16):
            batch = [t if t.strip() else " " for t in texts[start:start + 16]]
            encodings = _state["tokenizer"].encode_batch(batch)
            available = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
            }
            feed = {name: available[name] for name in _state["input_names"]}
            logits = _state["session"].run(None, feed)[0]
            probabilities = 1.0 / (1.0 + np.exp(-logits))
            for row in probabilities:
                scores.append(float(np.max(row)))
    except Exception as error:
        print("AI scoring failed:", error)
        return [None] * len(texts)
    return scores


LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

PROFANITY = re.compile(
    r"\b(fuck|fucking|fucker|motherfucker|shit|shitty|bullshit|bitch|asshole|bastard|dumbass|jackass)\b"
)
INSULTS = re.compile(
    r"\b(idiot|idiots|stupid|moron|morons|dumb|loser|losers|pathetic|worthless|scum|ugly)\b"
)
THREATS = re.compile(
    r"\b(kill you|kill yourself|kill urself|kys|go die|hope you die|i will find you|i'll find you|ill find you)\b"
)
LINK = re.compile(r"(https?://|www\.)\S+|\b[a-z0-9-]+\.(com|net|org|xyz|ru|top|info)\b")

SPAM_PHRASES = [
    "click the link", "click here", "link in bio", "dm me", "message me on", "whatsapp",
    "telegram", "t.me/", "free gift", "giveaway", "you won", "claim your", "earn money",
    "make money", "work from home", "investment", "forex", "bitcoin", "crypto", "cashapp",
    "subscribe to my channel", "sub to my channel", "check out my channel", "check my channel",
    "promo code", "18+",
]


def rule_check(text):
    points = 0
    reasons = []
    lowered = text.lower()
    clean = re.sub(r"(.)\1{2,}", r"\1", lowered.translate(LEET))

    if THREATS.search(clean):
        points += 70
        reasons.append("Threat or encouragement of self-harm")
    if PROFANITY.search(clean):
        points += 30
        reasons.append("Profanity")
    if INSULTS.search(clean):
        points += 15
        reasons.append("Insulting language")

    spam_hits = [phrase for phrase in SPAM_PHRASES if phrase in lowered]
    if spam_hits:
        points += min(35 + 10 * (len(spam_hits) - 1), 55)
        reasons.append("Spam or scam wording: " + ", ".join(spam_hits[:3]))

    link_count = len(LINK.findall(lowered))
    if link_count:
        points += 30 + (20 if link_count > 1 else 0)
        reasons.append("Contains a link" if link_count == 1 else "Contains multiple links")

    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) >= 15 and sum(ch.isupper() for ch in letters) / len(letters) > 0.7:
        points += 10
        reasons.append("Shouting (mostly capital letters)")

    if re.search(r"(.)\1{7,}", text):
        points += 10
        reasons.append("Repeated characters")

    return min(points, 100), reasons


def decide(risk):
    if risk >= REJECT_FROM:
        return "reject"
    if risk >= REVIEW_FROM:
        return "review"
    return "approve"


def moderate_batch(texts):
    texts = [t or "" for t in texts]
    toxicity_list = ai_scores(texts)
    results = []
    for text, toxicity in zip(texts, toxicity_list):
        rule_points, reasons = rule_check(text)
        ai_points = 0
        if toxicity is not None:
            ai_points = round(toxicity * 85)
            if toxicity >= 0.5:
                reasons.insert(0, "AI model flags toxic language (score " + format(toxicity, ".2f") + ")")
        risk = min(100, ai_points + rule_points)
        results.append({
            "risk_score": risk,
            "decision": decide(risk),
            "toxicity": None if toxicity is None else round(toxicity, 4),
            "reasons": reasons,
        })
    return results
