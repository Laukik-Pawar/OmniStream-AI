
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
from app.services.preference_weighting import weight_preferences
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
    """
    Experimental recommendation pipeline.

    Includes:
    - Cross-platform interaction history
    - Semantic topic grouping
    - Interest extraction
    - Temporal preference weighting
    - Personalized query generation
    - Content retrieval
    - Semantic reranking
    - Duplicate and consumed-content filtering
    - Freshness and language-aware ranking
    - MMR diversity ranking
    """

    if 'reddit_credentials' not in session:

        return jsonify({
            'success': False,
            'error': 'Connect Reddit to test search queries.'
        }), 401

    try:

        # --------------------------------------------------
        # 1. Fetch Reddit interaction history.
        # --------------------------------------------------

        reddit_service = RedditService(
            session['reddit_credentials']
        )

        reddit_history = (
            reddit_service.fetch_history(limit=15)
            or []
        )

        # --------------------------------------------------
        # 2. Fetch YouTube interaction history.
        # --------------------------------------------------

        youtube_history = []

        if session.get('youtube_credentials'):

            try:

                youtube_history = (
                    YouTubeService.fetch_liked_videos(
                        session['youtube_credentials'],
                        limit=15
                    )
                    or []
                )

            except Exception:

                logging.exception(
                    'YouTube history fetch failed'
                )

        # --------------------------------------------------
        # 3. Combine interaction history.
        # --------------------------------------------------

        history = reddit_history + youtube_history

        # --------------------------------------------------
        # 4. Semantic topic grouping.
        # --------------------------------------------------

        topic_groups = group_interactions(
            history
        )

        # --------------------------------------------------
        # 5. Extract meaningful user interests.
        # --------------------------------------------------

        interest_profiles = extract_interests(
            topic_groups
        )

        # --------------------------------------------------
        # 6. Apply recent and long-term preference weighting.
        # --------------------------------------------------

        preference_results = weight_preferences(
            topic_groups,
            interest_profiles
        )

        interest_profiles = preference_results["profiles"]

        # --------------------------------------------------
        # 7. Generate personalized search queries.
        # --------------------------------------------------

        queries = generate_queries(
            interest_profiles,
            topic_groups,
            max_queries=5
        )

        # --------------------------------------------------
        # 8. Initialize retrieval results.
        # --------------------------------------------------

        retrieval_results = {
            "candidates": [],
            "summary": {
                "status": "not_requested"
            }
        }

        # --------------------------------------------------
        # 9. Initialize filtering results.
        # --------------------------------------------------

        filtering_results = {
            "summary": {
                "status": "not_requested"
            },
            "removed_candidates": []
        }

        # --------------------------------------------------
        # 10. Initialize context ranking results.
        # --------------------------------------------------

        context_results = {
            "summary": {
                "status": "not_requested"
            },
            "rejected_candidates": []
        }

        # --------------------------------------------------
        # 11. Initialize diversity results.
        # --------------------------------------------------

        diversity_results = {
            "summary": {
                "status": "not_requested"
            },
            "rejected_candidates": []
        }

        # --------------------------------------------------
        # 12. Retrieve content using Google Custom Search.
        # --------------------------------------------------

        if request.args.get("retrieve") == "1":

            retrieval_results = retrieve_candidates(
                queries,
                results_per_query=10
            )

            # ----------------------------------------------
            # 13. Apply semantic reranking.
            # ----------------------------------------------

            if request.args.get("rerank") == "1":

                retrieval_results["candidates"] = (
                    rerank_candidates(
                        retrieval_results["candidates"]
                    )
                )

                # ------------------------------------------
                # 14. Remove duplicate and consumed content.
                # ------------------------------------------

                if request.args.get("filter") == "1":

                    filtering_results = filter_candidates(
                        retrieval_results["candidates"],
                        history
                    )

                    retrieval_results["candidates"] = (
                        filtering_results["candidates"]
                    )

                    # --------------------------------------
                    # 15. Apply freshness and language-aware
                    #     ranking before diversity selection.
                    # --------------------------------------

                    if request.args.get("context") == "1":

                        context_results = apply_context_ranking(
                            retrieval_results["candidates"]
                        )

                        retrieval_results["candidates"] = (
                            context_results["candidates"]
                        )

                    # --------------------------------------
                    # 16. Apply MMR diversity ranking.
                    # --------------------------------------

                    if request.args.get("diversify") == "1":

                        diversity_results = diversify_candidates(
                            retrieval_results["candidates"],
                            top_k=20
                        )

                        retrieval_results["candidates"] = (
                            diversity_results["candidates"]
                        )

        # --------------------------------------------------
        # 17. Return complete experimental results.
        # --------------------------------------------------

        return jsonify({

            'success': True,

            'source_count': len(history),

            'reddit_count': len(reddit_history),

            'youtube_count': len(youtube_history),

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

            'interest_profiles': interest_profiles,

            'preference_summary': (
                preference_results['summary']
            ),

            'queries': queries,

            'candidate_recommendations': (
                retrieval_results['candidates']
            ),

            'retrieval_summary': (
                retrieval_results['summary']
            ),

            'filtering_summary': (
                filtering_results['summary']
            ),

            'removed_candidates': (
                filtering_results['removed_candidates']
            ),

            'context_summary': (
                context_results['summary']
            ),

            'context_rejected_candidates': (
                context_results['rejected_candidates']
            ),

            'diversity_summary': (
                diversity_results['summary']
            ),

            'diversity_rejected_candidates': (
                diversity_results['rejected_candidates']
            )
        })

    except ValueError as exc:

        return jsonify({
            'success': False,
            'error': str(exc)
        }), 400

    except Exception:

        logging.exception(
            'Experimental query preview failed'
        )

        return jsonify({
            'success': False,
            'error': 'Unable to generate query preview.'
        }), 500
