import os

import logging
import psycopg2

from psycopg2.extras import RealDictCursor
from flask import Blueprint, jsonify, session, request

from app.services.reddit_service import RedditService
from app.services.youtube_service import YouTubeService
from app.services.content_service import ContentService

from app.services.topic_grouping import group_interactions
from app.services.interest_extractor import extract_interests
from app.services.adaptive_preference_weighting import weight_preferences

from app.services.unified_history_service import UnifiedHistoryService
from app.services.query_generator import generate_queries
from app.services.experimental_retrieval import retrieve_candidates
from app.services.experimental_reranking import rerank_candidates
from app.services.experimental_filtering import filter_candidates
from app.services.experimental_diversity import diversify_candidates
from app.services.experimental_context_ranking import apply_context_ranking

from app.services.personalized_recommendation_service import (
    PersonalizedRecommendationService
)

from app.services.recommendation_storage_service import (
    RecommendationStorageService
)
dashboard_bp = Blueprint('dashboard', __name__)


def get_db_connection():
    """Helper to get a Postgres connection."""

    db_url = os.environ.get('DATABASE_URL')

    if not db_url:
        raise ValueError("DATABASE_URL is not set")

    return psycopg2.connect(db_url)


# ==========================================================
# EXISTING RECOMMENDATION ENDPOINT
# ==========================================================

@dashboard_bp.route('/recommendations', methods=['GET'])
def get_recommendations():
    """
    Hybrid infinite-scroll endpoint.

    Serves pre-computed recommendations from the database first,
    then uses live Google Custom Search when more results are needed.
    """

    if session.get("user_identifier") not in {x.strip() for x in os.getenv("VERIFIED_LEGACY_USERS", "").split(",") if x.strip()}:
        return jsonify([])
    query_genre = request.args.get('q', '').strip()
    offset = request.args.get('offset', 0, type=int)
    limit = 4

    if not query_genre:
        return jsonify([])

    results = []

    try:

        # 1. Retrieve pre-computed recommendations.
        with get_db_connection() as conn:

            with conn.cursor(
                cursor_factory=RealDictCursor
            ) as cursor:

                cursor.execute(
                    """
                    SELECT
                        title,
                        url,
                        snippet,
                        source_domain,
                        genre,
                        matched_query,
                        image_url,
                        time_block
                    FROM recommendations
                    WHERE user_identifier = %s AND genre ILIKE %s
                    ORDER BY id DESC
                    OFFSET %s LIMIT %s
                    """,
                    (session['user_identifier'], query_genre, offset, limit)
                )

                db_items = cursor.fetchall()

                results = [
                    dict(item)
                    for item in db_items
                ]

        # 2. Use live search if database results are insufficient.
        if False:  # Live fallback disabled to prevent arbitrary search quota abuse.

            needed = limit - len(results)

            content_service = ContentService()

            live_items = content_service.scrape_content(
                f"{query_genre} recommendations",
                num_results=needed
            )

            for item in live_items:

                results.append({
                    'title': item.get('title'),

                    'url': (
                        item.get('link')
                        or item.get('url')
                    ),

                    'snippet': item.get('snippet', ''),

                    'source_domain': item.get(
                        'source_domain', 'web'
                    ),

                    'genre': query_genre,

                    'image_url': item.get('image_url', ''),

                    'matched_query': (
                        f"{query_genre} recommendations"
                    )
                })

        return jsonify(results)

    except Exception as e:

        print(f"Error fetching recommendations: {e}")

        return jsonify([]), 500


# ==========================================================
# REDDIT INGESTION ENDPOINT
# ==========================================================

@dashboard_bp.route('/ingest-reddit', methods=['POST'])
def ingest_reddit():
    """Ingest the user's upvoted Reddit posts."""

    if 'reddit_credentials' not in session:

        return jsonify({
            'error': 'Not authenticated with Reddit'
        }), 401

    try:

        service = RedditService(
            session['reddit_credentials']
        )

        count = service.ingest_upvoted_posts(
            limit=50
        )

        return jsonify({
            'success': True,
            'message': f'Ingested {count} new posts',
            'count': count
        })

    except Exception as e:

        return jsonify({
            'success': False,
            'error': 'Unable to ingest Reddit history'
        }), 500



# ==========================================================
# EXPERIMENTAL RECOMMENDATION ENDPOINTS
# ==========================================================

def get_experimental_identity():

    reddit_credentials = session.get(
        "reddit_credentials"
    )

    if not isinstance(reddit_credentials, dict):
        raise PermissionError("Connect Reddit first.")

    reddit_username = (
        reddit_credentials.get("username")
        or reddit_credentials.get("reddit_username")
    )

    user_identifier = (
        session.get("user_identifier")
        or reddit_username
    )

    if (
        not reddit_username
        or user_identifier != reddit_username
        or user_identifier.lower() == "youtube_user"
    ):
        raise PermissionError("Invalid session identity.")

    return {
        "user_identifier": user_identifier,
        "reddit_credentials": reddit_credentials,
        "youtube_credentials": session.get(
            "youtube_credentials"
        )
    }


def experimental_storage_allowed(user_identifier):

    enabled = (
        os.getenv(
            "ENABLE_RECOMMENDATION_STORAGE",
            "false"
        ).lower() == "true"
    )

    allowed_user = os.getenv(
        "PERSISTENT_INTEREST_TEST_USER",
        ""
    )

    return bool(
        enabled
        and user_identifier
        and user_identifier.lower() != "youtube_user"
        and (user_identifier == allowed_user or
             os.getenv("ENABLE_MULTI_USER_RECOMMENDATION_STORAGE", "false").lower() == "true")
    )


def experimental_response(payload, status=200):

    response = jsonify(payload)

    response.headers["Cache-Control"] = (
        "no-store, private"
    )

    return response, status


# ==========================================================
# 1. STATELESS EXPERIMENTAL GENERATION
# ==========================================================

@dashboard_bp.route(
    "/experimental/queries",
    methods=["POST"]
)
def experimental_queries():

    try:

        identity = get_experimental_identity()
        if not request.is_json:
            return experimental_response({"success": False, "error": "JSON required."}, 400)

        service = PersonalizedRecommendationService()

        result = service.generate(

            **identity,

            retrieve=(
                request.args.get("retrieve") == "1"
            ),

            rerank=(
                request.args.get("rerank") == "1"
            ),

            filter_consumed=(
                request.args.get("filter") == "1"
            ),

            context=(
                request.args.get("context") == "1"
            ),

            diversify=(
                request.args.get("diversify") == "1"
            ),

            allow_persistence=False
        )

        return experimental_response(
            result,
            200 if result["success"] else 422
        )

    except PermissionError:

        return experimental_response({
            "success": False,
            "error": "Connect Reddit again."
        }, 401)

    except Exception:

        logging.exception(
            "Experimental recommendation generation failed"
        )

        return experimental_response({
            "success": False,
            "error": "Unable to generate recommendations."
        }, 500)


# ==========================================================
# 2. GENERATE AND STORE PERSONALIZED FEED
# ==========================================================

@dashboard_bp.route(
    "/experimental/generate",
    methods=["POST"]
)
def experimental_generate():

    try:

        identity = get_experimental_identity()

        if not experimental_storage_allowed(
            identity["user_identifier"]
        ):

            return experimental_response({
                "success": False,
                "error": "Recommendation storage is disabled."
            }, 403)

        # Restrict browser requests to the same origin.
        # Keep disabled outside verified local development.

        origin = request.headers.get("Origin")

        if (
            not origin
            or origin != request.host_url.rstrip("/")
            or not request.is_json
        ):

            return experimental_response({
                "success": False,
                "error": "Invalid request origin or format."
            }, 403)

        service = PersonalizedRecommendationService()

        result = service.generate_and_store(

            **identity,

            trigger_type="manual"
        )

        if result.get("status") == "already_running":

            return experimental_response(
                result, 409
            )

        if result.get("status") == "failed":

            return experimental_response(
                result, 500
            )

        return experimental_response(
            result,
            200 if result["success"] else 422
        )

    except PermissionError:

        return experimental_response({
            "success": False,
            "error": "Connect Reddit again."
        }, 401)

    except Exception:

        logging.exception(
            "Stored recommendation generation failed"
        )

        return experimental_response({
            "success": False,
            "error": "Unable to generate personalized feed."
        }, 500)


# ==========================================================
# 3. RETRIEVE LATEST STORED FEED
# ==========================================================

@dashboard_bp.route(
    "/experimental/feed",
    methods=["GET"]
)
def experimental_feed():

    try:

        identity = get_experimental_identity()

        user_identifier = identity["user_identifier"]

        if os.getenv("ENABLE_RECOMMENDATION_STORAGE", "false").lower() != "true":

            return experimental_response({
                "success": False,
                "error": "Recommendation storage is disabled."
            }, 403)

        limit = request.args.get(
            "limit", 20, type=int
        )

        offset = request.args.get(
            "offset", 0, type=int
        )

        storage = RecommendationStorageService()

        result = storage.get_latest_feed(
            user_identifier=user_identifier,
            limit=limit,
            offset=offset
        )

        return experimental_response({
            "success": True,
            "manual_generation_enabled": experimental_storage_allowed(user_identifier),
            **result
        })

    except PermissionError:

        return experimental_response({
            "success": False,
            "error": "Connect Reddit again."
        }, 401)

    except Exception:

        logging.exception(
            "Unable to retrieve personalized feed"
        )

        return experimental_response({
            "success": False,
            "error": "Unable to retrieve personalized feed."
        }, 500)


# ==========================================================
# 4. RECOMMENDATION GENERATION HISTORY
# ==========================================================

@dashboard_bp.route(
    "/experimental/runs",
    methods=["GET"]
)
def experimental_runs():

    try:

        identity = get_experimental_identity()

        user_identifier = identity["user_identifier"]

        if os.getenv("ENABLE_RECOMMENDATION_STORAGE", "false").lower() != "true":

            return experimental_response({
                "success": False,
                "error": "Recommendation storage is disabled."
            }, 403)

        limit = request.args.get(
            "limit", 10, type=int
        )

        storage = RecommendationStorageService()

        result = storage.get_run_history(
            user_identifier=user_identifier,
            limit=limit
        )

        return experimental_response({
            "success": True,
            **result
        })

    except PermissionError:

        return experimental_response({
            "success": False,
            "error": "Connect Reddit again."
        }, 401)

    except Exception:

        logging.exception(
            "Unable to retrieve recommendation history"
        )

        return experimental_response({
            "success": False,
            "error": "Unable to retrieve recommendation history."
        }, 500)


@dashboard_bp.route("/experimental/schedule-preference", methods=["GET", "POST"])
def experimental_schedule_preference():
    from contextlib import closing

    try:
        user = get_experimental_identity()["user_identifier"]
        if request.method == "POST":
            if request.headers.get("Origin") != request.host_url.rstrip("/") or not request.is_json:
                return experimental_response({"success": False, "error": "Invalid request."}, 403)
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict) or type(payload.get("enabled")) is not bool:
                return experimental_response({"success": False, "error": "Boolean enabled required."}, 400)
        with closing(get_db_connection()) as conn:
            with conn:
                with conn.cursor() as cursor:
                    if request.method == "POST":
                        cursor.execute("""
                            INSERT INTO recommendation_schedule_preferences
                                (user_identifier, enabled, consented_at, updated_at)
                            VALUES (%s, %s, CASE WHEN %s THEN NOW() ELSE NULL END, NOW())
                            ON CONFLICT (user_identifier) DO UPDATE SET
                                enabled = EXCLUDED.enabled,
                                consented_at = EXCLUDED.consented_at,
                                updated_at = NOW()
                        """, (user, payload["enabled"], payload["enabled"]))
                    cursor.execute("""
                        SELECT enabled FROM recommendation_schedule_preferences
                        WHERE user_identifier = %s
                    """, (user,))
                    row = cursor.fetchone()
        return experimental_response({
            "success": True,
            "enabled": bool(row and row[0]),
            "database_enrollment_active": os.getenv(
                "ENABLE_DATABASE_SCHEDULED_ENROLLMENT", "false"
            ).lower() == "true"
        })
    except PermissionError:
        return experimental_response({"success": False, "error": "Connect Reddit again."}, 401)
    except Exception as exc:
        logging.warning("Schedule preference request failed: %s", type(exc).__name__)
        return experimental_response({"success": False, "error": "Unable to access scheduling preference."}, 500)


@dashboard_bp.route("/account/delete", methods=["POST"])
def delete_account():
    from contextlib import closing
    from flask import current_app
    if os.getenv("ENABLE_ACCOUNT_DELETION", "false").lower() != "true":
        return experimental_response({"success": False, "error": "Deletion unavailable"}, 503)
    user = get_experimental_identity()["user_identifier"]
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or body.get("confirmation") != "DELETE":
        return experimental_response({"success": False, "error": "Confirmation required"}, 400)
    try:
        with closing(get_db_connection()) as conn:
            with conn:
                with conn.cursor() as cursor:
                    cursor.execute("SET LOCAL lock_timeout = '5s'")
                    cursor.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("account-delete:" + user.lower(),))
                    cursor.execute("""
                        INSERT INTO account_deletion_requests (user_identifier, status)
                        VALUES (%s, 'processing')
                        ON CONFLICT (user_identifier) DO UPDATE SET status = 'processing'
                    """, (user,))
                    cursor.execute("SELECT reddit_token, youtube_token FROM user_oauth_tokens WHERE lower(user_identifier)=lower(%s)", (user,))
                    tokens = cursor.fetchall()
                    cursor.execute("SELECT reddit_refresh_token FROM users WHERE lower(reddit_username)=lower(%s)", (user,))
                    legacy = cursor.fetchall()
                    for table in (
                        "interest_profile_interactions", "personalized_recommendations",
                        "processed_interactions", "user_interest_profiles",
                        "recommendation_runs", "item_mappings", "recommendations",
                        "temporal_clusters", "verified_interactions", "interaction_sync_state",
                        "recommendation_schedule_preferences", "user_oauth_tokens"
                    ):
                        cursor.execute("DELETE FROM " + table + " WHERE lower(user_identifier) = lower(%s)", (user,))
                    cursor.execute("DELETE FROM reddit_interactions WHERE user_id IN (SELECT id FROM users WHERE lower(reddit_username) = lower(%s))", (user,))
                    cursor.execute("DELETE FROM users WHERE lower(reddit_username) = lower(%s)", (user,))
                    cursor.execute("UPDATE account_deletion_requests SET status='completed', completed_at=NOW() WHERE user_identifier=%s", (user,))
    except Exception:
        current_app.logger.warning("Account deletion transaction failed")
        return experimental_response({"success": False, "error": "Deletion could not complete. Retry or contact support."}, 503)
    # Revoke after the local transaction commits; provider failures cannot
    # undo local deletion. Never persist tokens for retries.
    import requests
    reddit_tokens = set()
    for token in [row[0] for row in tokens] + [session.get("reddit_credentials")]:
        if isinstance(token, dict) and isinstance(token.get("refresh_token"), str):
            reddit_tokens.add(token["refresh_token"])
    for row in legacy:
        if isinstance(row[0], str) and row[0]:
            reddit_tokens.add(row[0])
    google_tokens = set()
    for token in [row[1] for row in tokens] + [session.get("youtube_credentials")]:
        if isinstance(token, dict):
            value = token.get("refresh_token") or token.get("token")
            if isinstance(value, str) and value:
                google_tokens.add(value)
    session.clear()
    revocation = {"reddit": "not_connected", "google": "not_connected"}
    for provider, values in (("reddit", reddit_tokens), ("google", google_tokens)):
        if not values:
            continue
        revocation[provider] = "requested"
        for value in values:
            try:
                if provider == "reddit":
                    response = requests.post(
                        "https://www.reddit.com/api/v1/revoke_token",
                        auth=(os.environ["REDDIT_CLIENT_ID"], os.environ["REDDIT_CLIENT_SECRET"]),
                        data={"token": value, "token_type_hint": "refresh_token"},
                        headers={"User-Agent": "web:omnistream-ai:v1.0"},
                        timeout=5, allow_redirects=False)
                else:
                    response = requests.post(
                        "https://oauth2.googleapis.com/revoke",
                        data={"token": value}, timeout=5, allow_redirects=False)
                if not 200 <= response.status_code < 300:
                    revocation[provider] = "manual_action_required"
            except Exception:
                revocation[provider] = "manual_action_required"
    return experimental_response({"success": True, "revocation": revocation})
