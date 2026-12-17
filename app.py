import csv
import io
import os
import re
from collections import Counter
from datetime import datetime, timezone
from functools import wraps
from urllib.parse import parse_qs, unquote, urlparse

import requests
from flask import Flask, Response, g, jsonify, request
from flask_cors import CORS
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token
from supabase import create_client

from moderation import load_model, moderate_batch

app = Flask(__name__)
CORS(app)

YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY")
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID")
ALLOWED_EMAILS = {
    email.strip().lower()
    for email in os.environ.get("ALLOWED_EMAILS", "").split(",")
    if email.strip()
}
YOUTUBE_COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"
DECISIONS = ("approve", "review", "reject")
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
YOUTUBE_LINK_PATTERN = re.compile(
    r"((?:https?://)?(?:[\w-]+\.)*(?:youtube\.com|youtu\.be|youtube-nocookie\.com)[^\s]*)",
    re.IGNORECASE,
)

supabase = None
if SUPABASE_URL and SUPABASE_KEY:
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    except Exception as error:
        print("Supabase connection failed:", error)


def require_login(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not GOOGLE_CLIENT_ID or not ALLOWED_EMAILS:
            return jsonify({"error": "Sign-in is not configured on the server"}), 500

        header = request.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return jsonify({"error": "Please sign in"}), 401

        token = header[7:].strip()
        try:
            info = id_token.verify_oauth2_token(
                token, google_requests.Request(), GOOGLE_CLIENT_ID, clock_skew_in_seconds=10
            )
        except Exception:
            return jsonify({"error": "Your session has expired. Please sign in again."}), 401

        email = (info.get("email") or "").lower()
        if not info.get("email_verified") or email not in ALLOWED_EMAILS:
            return jsonify({"error": "This Google account is not allowed to use this tool."}), 403

        g.user = {"email": email, "name": info.get("name") or email, "picture": info.get("picture")}
        return view(*args, **kwargs)

    return wrapper


def extract_video_id(value):
    """Accepts almost any YouTube link (or a plain 11-character ID) and returns the video ID."""
    value = unquote((value or "").strip())
    if VIDEO_ID_PATTERN.match(value):
        return value

    match = YOUTUBE_LINK_PATTERN.search(value)
    if not match:
        return None

    link = match.group(1)
    if not link.lower().startswith("http"):
        link = "https://" + link
    try:
        parsed = urlparse(link)
    except ValueError:
        return None

    host = (parsed.hostname or "").lower()
    parts = [part for part in parsed.path.split("/") if part]

    if host.endswith("youtu.be"):
        candidate = parts[0] if parts else ""
    else:
        query = parse_qs(parsed.query)
        if "v" in query:
            candidate = query["v"][0]
        elif len(parts) >= 2 and parts[0] in ("shorts", "live", "embed", "v", "e", "vi", "watch"):
            candidate = parts[1]
        else:
            candidate = ""

    return candidate if VIDEO_ID_PATTERN.match(candidate) else None


def link_error(value):
    """Explains why a pasted link cannot be used."""
    text = (value or "").lower()
    if "/clip/" in text:
        return "That is a clip link. Please open the original video and paste that link instead."
    if "/playlist" in text:
        return "That is a playlist link. Please paste a link to a single video."
    if any(part in text for part in ("/channel/", "/@", "/c/", "/user/")):
        return "That is a channel link. Please paste a link to a single video."
    return "Please provide a valid YouTube video link or 11-character video ID."


def get_limit(default=20):
    try:
        limit = int(request.args.get("limit", default))
    except ValueError:
        limit = default
    return max(1, min(limit, 100))


def clean_reason(reason):
    return reason.split(" (score")[0].split(":")[0]


def safe_cell(value):
    text = "" if value is None else str(value)
    if text[:1] in ("=", "+", "-", "@"):
        return "'" + text
    return text


@app.route("/")
def home():
    return jsonify({
        "status": "running",
        "database_connected": supabase is not None,
        "model_loaded": load_model(),
        "sign_in_configured": bool(GOOGLE_CLIENT_ID and ALLOWED_EMAILS),
    })


@app.route("/login")
@require_login
def login():
    return jsonify({"ok": True, **g.user})


@app.route("/comments")
@require_login
def get_comments():
    if not YOUTUBE_API_KEY:
        return jsonify({"error": "YOUTUBE_API_KEY is not set on the server"}), 500

    video_input = request.args.get("video", "")
    video_id = extract_video_id(video_input)
    if not video_id:
        return jsonify({"error": link_error(video_input)}), 400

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
        comment["final_decision"] = None

    saved = False
    save_error = None
    if supabase and comments:
        rows = [{**c, "video_id": video_id} for c in comments]
        for row in rows:
            row.pop("final_decision", None)
        try:
            supabase.table("comments").upsert(rows, on_conflict="comment_id").execute()
            saved = True
        except Exception as error:
            save_error = str(error)
            print("Saving to database failed:", error)

        try:
            ids = [c["comment_id"] for c in comments]
            existing = supabase.table("comments").select("comment_id,final_decision").in_("comment_id", ids).execute()
            overrides = {row["comment_id"]: row.get("final_decision") for row in existing.data}
            for comment in comments:
                comment["final_decision"] = overrides.get(comment["comment_id"])
        except Exception as error:
            print("Could not load moderator decisions:", error)

    return jsonify({
        "video_id": video_id,
        "count": len(comments),
        "saved_to_database": saved,
        "save_error": save_error,
        "comments": comments,
    })


@app.route("/history")
@require_login
def history():
    if not supabase:
        return jsonify({"error": "Database is not connected"}), 503

    video_value = request.args.get("video", "")
    video_id = extract_video_id(video_value) if video_value else None
    if video_value and not video_id:
        return jsonify({"error": link_error(video_value)}), 400

    try:
        query = supabase.table("comments").select("*")
        if video_id:
            query = query.eq("video_id", video_id)
        result = query.order("published_at", desc=True).limit(get_limit(50)).execute()
    except Exception as error:
        return jsonify({"error": str(error)}), 500

    return jsonify({"count": len(result.data), "comments": result.data})


@app.route("/moderate", methods=["POST"])
@require_login
def moderate():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Please provide some text"}), 400
    result = moderate_batch([text])[0]
    result["text"] = text
    return jsonify(result)


@app.route("/review", methods=["POST"])
@require_login
def review():
    if not supabase:
        return jsonify({"error": "Database is not connected"}), 503

    data = request.get_json(silent=True) or {}
    comment_id = data.get("comment_id")
    decision = data.get("decision")
    if not comment_id or (decision not in DECISIONS and decision != "clear"):
        return jsonify({"error": "comment_id and a valid decision are required"}), 400

    if decision == "clear":
        changes = {"final_decision": None, "reviewed_at": None, "reviewed_by": None}
    else:
        changes = {
            "final_decision": decision,
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
            "reviewed_by": g.user["email"],
        }

    try:
        supabase.table("comments").update(changes).eq("comment_id", comment_id).execute()
    except Exception as error:
        return jsonify({"error": str(error)}), 500

    return jsonify({"ok": True, "comment_id": comment_id, "final_decision": changes["final_decision"]})


@app.route("/stats")
@require_login
def stats():
    if not supabase:
        return jsonify({"error": "Database is not connected"}), 503

    video_value = request.args.get("video", "")
    video_id = extract_video_id(video_value) if video_value else None
    if video_value and not video_id:
        return jsonify({"error": link_error(video_value)}), 400

    try:
        query = supabase.table("comments").select("video_id,decision,final_decision,risk_score,reasons,published_at")
        if video_id:
            query = query.eq("video_id", video_id)
        rows = query.order("fetched_at", desc=True).limit(1000).execute().data
    except Exception as error:
        return jsonify({"error": str(error)}), 500

    auto_counts = Counter()
    final_counts = Counter()
    reason_counts = Counter()
    per_day = {}
    histogram = [0] * 10
    videos = set()
    reviewed = 0
    agreed = 0
    pending = 0

    for row in rows:
        videos.add(row.get("video_id"))
        auto = row.get("decision")
        override = row.get("final_decision")
        final = override or auto
        if auto:
            auto_counts[auto] += 1
        if final:
            final_counts[final] += 1
        if override:
            reviewed += 1
            if override == auto:
                agreed += 1
        elif auto == "review":
            pending += 1
        score = row.get("risk_score")
        if score is not None:
            histogram[min(int(score) // 10, 9)] += 1
        for reason in row.get("reasons") or []:
            reason_counts[clean_reason(reason)] += 1
        day = (row.get("published_at") or "")[:10]
        if day and final:
            bucket = per_day.setdefault(day, {"approve": 0, "review": 0, "reject": 0})
            bucket[final] += 1

    days = sorted(per_day)[-14:]
    return jsonify({
        "total": len(rows),
        "videos": len(videos),
        "reviewed": reviewed,
        "pending_review": pending,
        "agreement_rate": round(100 * agreed / reviewed) if reviewed else None,
        "auto_decisions": {key: auto_counts.get(key, 0) for key in DECISIONS},
        "final_decisions": {key: final_counts.get(key, 0) for key in DECISIONS},
        "histogram": histogram,
        "top_reasons": reason_counts.most_common(8),
        "per_day": {
            "labels": days,
            "approve": [per_day[d]["approve"] for d in days],
            "review": [per_day[d]["review"] for d in days],
            "reject": [per_day[d]["reject"] for d in days],
        },
    })


@app.route("/export")
@require_login
def export():
    if not supabase:
        return jsonify({"error": "Database is not connected"}), 503

    try:
        rows = (
            supabase.table("comments")
            .select("comment_id,video_id,text,decision,risk_score,toxicity,final_decision,reviewed_at,reviewed_by")
            .order("fetched_at", desc=True)
            .limit(1000)
            .execute()
            .data
        )
    except Exception as error:
        return jsonify({"error": str(error)}), 500

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([
        "comment_id", "video_id", "text", "auto_decision", "risk_score",
        "toxicity", "moderator_label", "reviewed_at", "reviewed_by",
    ])
    for row in rows:
        if not row.get("final_decision"):
            continue
        writer.writerow([
            safe_cell(row.get("comment_id")),
            safe_cell(row.get("video_id")),
            safe_cell(row.get("text")),
            safe_cell(row.get("decision")),
            safe_cell(row.get("risk_score")),
            safe_cell(row.get("toxicity")),
            safe_cell(row.get("final_decision")),
            safe_cell(row.get("reviewed_at")),
            safe_cell(row.get("reviewed_by")),
        ])

    return Response(
        "\ufeff" + buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=moderated_comments.csv"},
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
