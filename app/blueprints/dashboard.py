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
                    WHERE genre ILIKE %s
                    ORDER BY id DESC
                    OFFSET %s LIMIT %s
                    """,
                    (query_genre, offset, limit)
                )

                db_items = cursor.fetchall()

                results = [
                    dict(item)
                    for item in db_items
                ]

        # 2. Use live search if database results are insufficient.
        if len(results) < limit:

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
            'error': str(e)
        }), 500


# ==========================================================
# EXPERIMENTAL PERSONALIZED RECOMMENDATION ENDPOINT
# ==========================================================


@dashboard_bp.route('/experimental/queries', methods=['GET'])
def experimental_queries():

    if 'reddit_credentials' not in session:

        return jsonify({
            'success': False,
            'error': 'Connect Reddit to generate recommendations.'
        }), 401

    try:

        # --------------------------------------
        # 1. Resolve existing session identity
        # --------------------------------------

        reddit_credentials = session[
            'reddit_credentials'
        ]

        youtube_credentials = session.get(
            'youtube_credentials'
        )

        reddit_username = (
            reddit_credentials.get('username')
            or reddit_credentials.get('reddit_username')
        )

        user_identifier = (
            session.get('user_identifier')
            or reddit_username
        )

        if not reddit_username or (
            user_identifier != reddit_username
        ):

            return jsonify({
                'success': False,
                'error': 'Invalid session identity. Reconnect Reddit.'
            }), 400

        # --------------------------------------
        # 2. Fetch unified interaction history
        # --------------------------------------

        unified_service = UnifiedHistoryService()

        history_result = unified_service.fetch_history(
            user_identifier=user_identifier,
            reddit_credentials=reddit_credentials,
            youtube_credentials=youtube_credentials,
            live_limit=50,
            history_limit=100,
            processing_limit=250
        )

        history = history_result[
            "interactions"
        ]

        consumed_history = history_result[
            "unique_interactions"
        ]

        history_summary = history_result[
            "summary"
        ]

        if not history:

            return jsonify({
                'success': False,
                'error': 'No interaction history available.',
                'history_summary': history_summary
            }), 422


        # --------------------------------------
        # 3. Persistent interest evolution
        # --------------------------------------

        persistence_enabled = (
            os.getenv(
                "ENABLE_PERSISTENT_INTERESTS", "false"
            ).lower() == "true"
        )

        allowed_user = os.getenv(
            "PERSISTENT_INTEREST_TEST_USER", ""
        )

        persistent_summary = {
            "status": "disabled",
            "mode": "stateless"
        }

        persistent_success = False

        if (
            persistence_enabled
            and allowed_user
            and user_identifier == allowed_user
        ):

            try:

                from app.services.interest_evolution_service import InterestEvolutionService

                evolution_service = InterestEvolutionService()

                evolution_result = (
                    evolution_service.update_interests(
                        user_identifier=user_identifier,
                        incoming_interactions=history
                    )
                )

                topic_groups = evolution_result[
                    "topic_groups"
                ]

                interest_profiles = evolution_result[
                    "interest_profiles"
                ]

                preference_results = {
                    "profiles": interest_profiles,

                    "summary": evolution_result[
                        "preference_summary"
                    ]
                }

                persistent_summary = evolution_result[
                    "summary"
                ]

                # Include previously processed interactions
                # in consumed-content filtering.

                consumed_history = (
                    consumed_history
                    + evolution_result["stored_interactions"]
                )

                persistent_success = bool(
                    topic_groups and interest_profiles
                )

                if not persistent_success:

                    persistent_summary["status"] = (
                        "empty_profiles"
                    )

            except Exception:

                logging.exception(
                    "Persistent interest update failed."
                )

                persistent_summary = {
                    "status": "error",
                    "mode": "stateless_fallback"
                }

        # --------------------------------------
        # 4. Stateless fallback
        # --------------------------------------

        if not persistent_success:

            topic_groups = group_interactions(
                history
            )

            interest_profiles = extract_interests(
                topic_groups
            )

            preference_results = weight_preferences(
                topic_groups,
                interest_profiles
            )

            interest_profiles = preference_results[
                "profiles"
            ]

            persistent_summary["mode"] = (
                "stateless_fallback"
                if persistence_enabled
                else "stateless"
            )


        # --------------------------------------
        # 6. Search query generation
        # --------------------------------------

        queries = generate_queries(
            interest_profiles,
            topic_groups,
            max_queries=5
        )

        # --------------------------------------
        # 7. Initialize recommendation stages
        # --------------------------------------

        retrieval_results = {
            "candidates": [],
            "summary": {
                "status": "not_requested"
            }
        }

        filtering_results = {
            "summary": {
                "status": "not_requested"
            },
            "removed_candidates": []
        }

        context_results = {
            "summary": {
                "status": "not_requested"
            },
            "rejected_candidates": []
        }

        diversity_results = {
            "summary": {
                "status": "not_requested"
            },
            "rejected_candidates": []
        }

        # --------------------------------------
        # 8. Candidate retrieval
        # --------------------------------------

        if request.args.get("retrieve") == "1":

            retrieval_results = retrieve_candidates(
                queries,
                results_per_query=10
            )

            # ----------------------------------
            # 9. Semantic reranking
            # ----------------------------------

            if request.args.get("rerank") == "1":

                retrieval_results["candidates"] = (
                    rerank_candidates(
                        retrieval_results["candidates"]
                    )
                )

                # ------------------------------
                # 10. Consumed-content filtering
                # ------------------------------

                if request.args.get("filter") == "1":

                    filtering_results = filter_candidates(
                        retrieval_results["candidates"],
                        consumed_history
                    )

                    retrieval_results["candidates"] = (
                        filtering_results["candidates"]
                    )

                # ------------------------------
                # 11. Context-aware ranking
                # ------------------------------

                if request.args.get("context") == "1":

                    context_results = apply_context_ranking(
                        retrieval_results["candidates"]
                    )

                    retrieval_results["candidates"] = (
                        context_results["candidates"]
                    )

                # ------------------------------
                # 12. Diversity ranking
                # ------------------------------

                if request.args.get("diversify") == "1":

                    diversity_results = diversify_candidates(
                        retrieval_results["candidates"],
                        top_k=20
                    )

                    retrieval_results["candidates"] = (
                        diversity_results["candidates"]
                    )

        # --------------------------------------
        # 13. Return diagnostic JSON
        # --------------------------------------

        return jsonify({

            'success': True,

            'persistent_interests_enabled': persistent_success,
            'persistent_interest_summary': persistent_summary,
            'personalization_mode': (
                'persistent_incremental' if persistent_success else 'stateless'
            ),
            'persistent_profile_count': persistent_summary.get('total_profile_count', 0),
            'stored_interaction_count': persistent_summary.get('stored_interaction_count', 0),

            # Existing frontend-compatible fields

            'source_count': len(history),

            'reddit_count': history_summary[
                "reddit_count"
            ],

            'youtube_count': history_summary[
                "youtube_count"
            ],

            # New historical retrieval statistics

            'history_summary': history_summary,

            'live_interaction_count': (
                history_summary["total_live_count"]
            ),

            'historical_interaction_count': (
                history_summary["total_historical_count"]
            ),

            'combined_interaction_count': (
                history_summary["combined_count"]
            ),

            'unique_interaction_count': (
                history_summary["unique_count"]
            ),

            'duplicates_removed': (
                history_summary["duplicates_removed"]
            ),

            'processed_interaction_count': (
                history_summary["processed_count"]
            ),

            'deduplication_summary': (
                history_summary["deduplication_summary"]
            ),

            'processing_summary': (
                history_summary["processing_summary"]
            ),

            # Topic grouping

            'topic_groups': [

                {
                    'topic': group['topic'],

                    'count': group['count'],

                    'sources': group['sources'],

                    'confidence': group['confidence'],

                    'method': group['method'],

                    'titles': [
                        item.get('title', '')
                        for item in group['interactions']
                    ]
                }

                for group in topic_groups
            ],

            # Interest profiles

            'interest_profiles': interest_profiles,

            'preference_summary': (
                preference_results["summary"]
            ),

            # Generated queries

            'queries': queries,

            # Recommendation results

            'candidate_recommendations': (
                retrieval_results["candidates"]
            ),

            'retrieval_summary': (
                retrieval_results["summary"]
            ),

            'filtering_summary': (
                filtering_results["summary"]
            ),

            'removed_candidates': (
                filtering_results["removed_candidates"]
            ),

            'context_summary': (
                context_results["summary"]
            ),

            'context_rejected_candidates': (
                context_results["rejected_candidates"]
            ),

            'diversity_summary': (
                diversity_results["summary"]
            ),

            'diversity_rejected_candidates': (
                diversity_results["rejected_candidates"]
            )
        })

    except ValueError as exc:

        return jsonify({
            'success': False,
            'error': str(exc)
        }), 400

    except Exception:

        logging.exception(
            'Experimental recommendation generation failed'
        )

        return jsonify({
            'success': False,
            'error': 'Unable to generate recommendations.'
        }), 500
