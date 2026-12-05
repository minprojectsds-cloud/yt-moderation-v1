import os
import re

import requests
from flask import Flask, jsonify, request
from flask_cors import CORS
from supabase import create_client

from moderation import load_model, moderate_batch

app = Flask(__name__)
CORS(app)

YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY")
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
YOUTUBE_COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"

supabase = None
if SUPABASE_URL and SUPABASE_KEY:
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    except Exception as error:
        print("Supabase connection failed:", error)


def extract_video_id(value):
    """Accepts a full YouTube link or a plain 11-character video ID."""
    value = (value or "").strip()
    match = re.search(r"(?:v=|/shorts/|youtu\.be/|/embed/|/live/)([A-Za-z0-9_-]{11})", value)
    if match:
        return match.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value
    return None


def get_limit(default=20):
    try:
        limit = int(request.args.get("limit", default))
    except ValueError:
        limit = default
    return max(1, min(limit, 100))


@app.route("/")
def home():
    return jsonify({
        "project": "Real-Time YouTube Comment Moderation System",
        "version": "v3",
        "status": "running",
        "database_connected": supabase is not None,
        "ai_model_loaded": load_model(),
        "usage": [
            "/comments?video=<video id or link>&limit=20",
            "/history?video=<optional>&decision=<optional>&limit=50",
            "POST /moderate with {\"text\": \"...\"}",
        ],
    })


@app.route("/comments")
def get_comments():
    if not YOUTUBE_API_KEY:
        return jsonify({"error": "YOUTUBE_API_KEY is not set on the server"}), 500

    video_id = extract_video_id(request.args.get("video", ""))
    if not video_id:
        return jsonify({"error": "Please provide a valid YouTube video ID or link"}), 400

    params = {
        "part": "snippet",
        "videoId": video_id,
        "maxResults": get_limit(20),
        "order": "time",
        "textFormat": "plainText",
        "key": YOUTUBE_API_KEY,
    }

    try:
        response = requests.get(YOUTUBE_COMMENTS_URL, params=params, timeout=15)
        data = response.json()
    except (requests.RequestException, ValueError):
        return jsonify({"error": "Could not reach the YouTube API"}), 502

    if response.status_code != 200:
        message = data.get("error", {}).get("message", "YouTube API error")
        return jsonify({"error": message}), response.status_code

    comments = []
    for item in data.get("items", []):
        snippet = item["snippet"]["topLevelComment"]["snippet"]
        comments.append({
            "comment_id": item["id"],
            "author": snippet.get("authorDisplayName"),
            "text": snippet.get("textDisplay"),
            "likes": snippet.get("likeCount", 0),
            "published_at": snippet.get("publishedAt"),
        })

    verdicts = moderate_batch([c["text"] for c in comments])
    for comment, verdict in zip(comments, verdicts):
        comment.update(verdict)

    summary = {"approve": 0, "review": 0, "reject": 0}
    for comment in comments:
        summary[comment["decision"]] += 1

    saved = False
    save_error = None
    if supabase and comments:
        rows = [{**c, "video_id": video_id} for c in comments]
        try:
            supabase.table("comments").upsert(rows, on_conflict="comment_id").execute()
            saved = True
        except Exception as error:
            save_error = str(error)
            print("Saving to database failed:", error)

    return jsonify({
        "video_id": video_id,
        "count": len(comments),
        "summary": summary,
        "saved_to_database": saved,
        "save_error": save_error,
        "comments": comments,
    })


@app.route("/history")
def history():
    if not supabase:
        return jsonify({"error": "Database is not connected"}), 503

    video_value = request.args.get("video", "")
    video_id = extract_video_id(video_value) if video_value else None
    decision = request.args.get("decision", "")

    try:
        query = supabase.table("comments").select("*")
        if video_id:
            query = query.eq("video_id", video_id)
        if decision in ("approve", "review", "reject"):
            query = query.eq("decision", decision)
        result = query.order("published_at", desc=True).limit(get_limit(50)).execute()
    except Exception as error:
        return jsonify({"error": str(error)}), 500

    return jsonify({"count": len(result.data), "comments": result.data})


@app.route("/moderate", methods=["POST"])
def moderate():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Please provide some text"}), 400
    result = moderate_batch([text])[0]
    result["text"] = text
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
