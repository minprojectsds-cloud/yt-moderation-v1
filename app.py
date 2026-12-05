import os
import re

import requests
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY")
YOUTUBE_COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"


def extract_video_id(value):
    """Accepts a full YouTube link or a plain 11-character video ID."""
    value = value.strip()
    match = re.search(r"(?:v=|/shorts/|youtu\.be/|/embed/|/live/)([A-Za-z0-9_-]{11})", value)
    if match:
        return match.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value
    return None


@app.route("/")
def home():
    return jsonify({
        "project": "Real-Time YouTube Comment Moderation System",
        "version": "v1",
        "status": "running",
        "usage": "/comments?video=<video id>&limit=20",
    })


@app.route("/comments")
def get_comments():
    if not YOUTUBE_API_KEY:
        return jsonify({"error": "YOUTUBE_API_KEY is not set on the server"}), 500

    video_id = extract_video_id(request.args.get("video", ""))
    if not video_id:
        return jsonify({"error": "Please provide a valid YouTube video ID or link"}), 400

    try:
        limit = int(request.args.get("limit", 20))
    except ValueError:
        limit = 20
    limit = max(1, min(limit, 100))

    params = {
        "part": "snippet",
        "videoId": video_id,
        "maxResults": limit,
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

    return jsonify({
        "video_id": video_id,
        "count": len(comments),
        "comments": comments,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
