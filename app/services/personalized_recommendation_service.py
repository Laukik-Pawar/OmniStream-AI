
import os
import logging
import time
from app.services.query_evaluation import (
    evaluate_queries
)
from app.services.clustering_evaluation import (
    evaluate_clustering
)
from app.services.recommendation_evaluation import (
    evaluate_recommendations
)

from app.services.unified_history_service import UnifiedHistoryService
from app.services.topic_grouping import group_interactions
from app.services.interest_extractor import extract_interests
from app.services.adaptive_preference_weighting import weight_preferences
from app.services.query_generator import generate_queries
from app.services.experimental_retrieval import retrieve_candidates
from app.services.experimental_reranking import rerank_candidates
from app.services.experimental_filtering import filter_candidates
from app.services.experimental_context_ranking import apply_context_ranking
from app.services.experimental_diversity import diversify_candidates
from app.services.interaction_deduplication import get_interaction_identity
from app.services.recommendation_storage_service import RecommendationStorageService


logger = logging.getLogger(__name__)


class PersonalizedRecommendationService:

    def __init__(self):

        self.history_service = UnifiedHistoryService()

    # ==========================================
    # 1. Validate user identity
    # ==========================================

    @staticmethod
    def validate_identity(
        user_identifier,
        reddit_credentials
    ):

        if not isinstance(reddit_credentials, dict):
            raise ValueError("Reddit credentials required")

        reddit_username = (
            reddit_credentials.get("username")
            or reddit_credentials.get("reddit_username")
        )

        if (
            not isinstance(user_identifier, str)
            or not user_identifier.strip()
            or not reddit_username
            or user_identifier != reddit_username
            or user_identifier.lower() == "youtube_user"
        ):
            raise ValueError("Invalid user identity")

    # ==========================================
    # 2. Persistent interest configuration
    # ==========================================

    @staticmethod
    def persistence_allowed(user_identifier):

        enabled = (
            os.getenv(
                "ENABLE_PERSISTENT_INTERESTS",
                "false"
            ).lower() == "true"
        )

        allowed_user = os.getenv(
            "PERSISTENT_INTEREST_TEST_USER",
            ""
        ).strip()

        return bool(
            enabled
            and allowed_user
            and user_identifier == allowed_user
        )

    # ==========================================
    # 3. Execute recommendation pipeline
    # ==========================================

    def generate(
        self,
        user_identifier,
        reddit_credentials,
        youtube_credentials=None,
        retrieve=True,
        rerank=True,
        filter_consumed=True,
        context=True,
        diversify=True,
        allow_persistence=False,
        max_queries=5,
        results_per_query=10,
        top_k=20
    ):

        pipeline_started_at = time.perf_counter()
        self.validate_identity(
            user_identifier,
            reddit_credentials
        )

        max_queries = max(
            1, min(int(max_queries), 5)
        )

        results_per_query = max(
            1, min(int(results_per_query), 10)
        )

        top_k = max(
            1, min(int(top_k), 20)
        )

        # --------------------------------------
        # Fetch unified history
        # --------------------------------------

        history_result = self.history_service.fetch_history(
            user_identifier=user_identifier,
            reddit_credentials=reddit_credentials,
            youtube_credentials=youtube_credentials,
            live_limit=50,
            history_limit=100,
            processing_limit=250
        )

        history = history_result["interactions"]

        consumed_history = history_result[
            "unique_interactions"
        ]

        history_summary = history_result["summary"]

        if not history:

            return {
                "success": False,
                "error": "No interaction history available.",
                "history_summary": history_summary
            }

        # --------------------------------------
        # Persistent interest evolution
        # --------------------------------------

        persistence_enabled = (
            allow_persistence
            and self.persistence_allowed(user_identifier)
        )

        persistent_success = False

        persistent_summary = {
            "status": "disabled",
            "mode": "stateless"
        }

        if persistence_enabled:

            try:

                from app.services.interest_evolution_service import (
                    InterestEvolutionService
                )

                evolution_result = (
                    InterestEvolutionService().update_interests(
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

                logger.exception(
                    "Persistent interest evolution failed"
                )

                persistent_summary = {
                    "status": "error",
                    "mode": "stateless_fallback"
                }

        # --------------------------------------
        # Stateless fallback
        # --------------------------------------
        clustering_seconds = None
        if not persistent_success:

            clustering_started_at = time.perf_counter()

            topic_groups = group_interactions(history)

            clustering_seconds = round(
                time.perf_counter() - clustering_started_at,
                4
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

        personalization_mode = (
            "persistent_incremental"
            if persistent_success
            else "stateless"
        )

        # --------------------------------------
        # Clustering quality evaluation
        # --------------------------------------

        clustering_evaluation = {
            "status": "not_evaluated"
        }

        try:

            if persistent_success:

                # Persistent profiles use a different
                # grouping algorithm and history scope.

                clustering_evaluation = {
                    "status": "not_applicable",
                    "reason": (
                        "Persistent interest evolution "
                        "requires separate evaluation."
                    )
                }

            else:

                clustering_evaluation = evaluate_clustering(

                    groups=topic_groups,

                    input_count=len(history),

                    execution_seconds=clustering_seconds
                )

                clustering_evaluation["mode"] = (
                    "stateless"
                )

        except Exception:

            logger.exception(
                "Clustering quality evaluation failed"
            )

            clustering_evaluation = {
                "status": "error",
                "error": (
                    "Unable to evaluate clustering quality."
                )
            }


        
        # --------------------------------------
        # Generate personalized search queries
        # --------------------------------------

        query_started_at = time.perf_counter()

        queries = generate_queries(
            interest_profiles,
            topic_groups,
            max_queries=max_queries
        )

        query_generation_seconds = round(
            time.perf_counter() - query_started_at,
            4
        )

        # --------------------------------------
        # Query quality evaluation
        # --------------------------------------

        query_evaluation_started_at = (
            time.perf_counter()
        )

        try:

            query_evaluation = evaluate_queries(

                queries=queries,

                interest_profiles=interest_profiles,

                max_queries=max_queries,

                execution_seconds=(
                    query_generation_seconds
                ),

                evaluate_semantic=True
            )

            if (
                query_evaluation.get(
                    "semantic_redundancy", {}
                ).get("status") == "error"
            ):

                query_evaluation["status"] = (
                    "partial_success"
                )

        except Exception:

            logger.exception(
                "Query quality evaluation failed"
            )

            query_evaluation = {
                "status": "error",
                "error": (
                    "Unable to evaluate query quality."
                )
            }

        query_evaluation["evaluation_seconds"] = round(
            time.perf_counter()
            - query_evaluation_started_at,
            4
        )


        # --------------------------------------
        # Initialize pipeline stage results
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

        candidates = []

        # --------------------------------------
        # Candidate retrieval
        # --------------------------------------

        if retrieve:

            retrieval_results = retrieve_candidates(
                queries,
                results_per_query=results_per_query,
                user_identifier=user_identifier
            )

            candidates = retrieval_results["candidates"]

            # ----------------------------------
            # Semantic reranking
            # ----------------------------------

            if rerank:

                candidates = rerank_candidates(
                    candidates
                )

                # ------------------------------
                # Consumed-content filtering
                # ------------------------------

                if filter_consumed:

                    filtering_results = filter_candidates(
                        candidates,
                        consumed_history
                    )

                    candidates = filtering_results[
                        "candidates"
                    ]

                # ------------------------------
                # Context-aware ranking
                # ------------------------------

                if context:

                    context_results = apply_context_ranking(
                        candidates
                    )

                    candidates = context_results[
                        "candidates"
                    ]

                # ------------------------------
                # Diversity optimization
                # ------------------------------

                if diversify:

                    diversity_results = diversify_candidates(
                        candidates,
                        top_k=top_k
                    )

                    candidates = diversity_results[
                        "candidates"
                    ]

        # --------------------------------------
        # Prepare stable recommendation identity
        # --------------------------------------

        final_candidates = []
        seen_identities = set()

        for candidate in candidates:

            item = dict(candidate)

            identity = get_interaction_identity({
                "source": "recommendation",
                "url": item.get("url", ""),
                "title": item.get("title", ""),
                "content": item.get("snippet", "")
            })

            if not identity:
                continue

            if identity in seen_identities:
                continue

            seen_identities.add(identity)

            item["canonical_identity"] = identity

            item["personalized_rank"] = (
                len(final_candidates) + 1
            )

            final_candidates.append(item)

        # --------------------------------------
        # Recommendation quality evaluation
        # --------------------------------------

        pipeline_latency = round(
            time.perf_counter() - pipeline_started_at,
            4
        )

        evaluation_started_at = time.perf_counter()

        evaluation_summary = {
            "status": "not_requested"
        }

        if retrieve:

            try:

                # Use a consistent identity namespace
                # for consumed-content comparison.

                consumed_identities = set()

                for interaction in consumed_history:

                    identity = get_interaction_identity({
                        "source": "recommendation",
                        "url": interaction.get("url", ""),
                        "title": interaction.get("title", ""),
                        "content": interaction.get("content", "")
                    })

                    if identity:
                        consumed_identities.add(identity)

                # Evaluate final ranked recommendations.

                evaluation_summary = evaluate_recommendations(

                    recommendations=final_candidates,

                    interest_profiles=interest_profiles,

                    embeddings=None,

                    consumed_identities=consumed_identities
                )

            except Exception:

                logger.exception(
                    "Recommendation quality evaluation failed"
                )

                evaluation_summary = {
                    "status": "error",
                    "error": (
                        "Unable to evaluate recommendation quality."
                    )
                }

        evaluation_summary["latency"] = {

            "pipeline_seconds": pipeline_latency,

            "evaluation_seconds": round(
                time.perf_counter() - evaluation_started_at,
                4
            ),

            "total_seconds": round(
                time.perf_counter() - pipeline_started_at,
                4
            )
        }

        # --------------------------------------
        # Return dashboard-compatible response
        # --------------------------------------

        return {

            
            "success": True,
            "evaluation_summary": evaluation_summary,
            "clustering_evaluation": clustering_evaluation,
            "query_evaluation": query_evaluation,

            "persistent_interests_enabled": (
                persistent_success
            ),

            "persistent_interest_summary": (
                persistent_summary
            ),

            "personalization_mode": (
                personalization_mode
            ),

            "persistent_profile_count": (
                persistent_summary.get(
                    "total_profile_count", 0
                )
            ),

            "stored_interaction_count": (
                persistent_summary.get(
                    "stored_interaction_count", 0
                )
            ),

            "source_count": len(history),

            "reddit_count": history_summary[
                "reddit_count"
            ],

            "youtube_count": history_summary[
                "youtube_count"
            ],

            "history_summary": history_summary,

            "live_interaction_count": history_summary[
                "total_live_count"
            ],

            "historical_interaction_count": history_summary[
                "total_historical_count"
            ],

            "combined_interaction_count": history_summary[
                "combined_count"
            ],

            "unique_interaction_count": history_summary[
                "unique_count"
            ],

            "duplicates_removed": history_summary[
                "duplicates_removed"
            ],

            "processed_interaction_count": history_summary[
                "processed_count"
            ],

            "deduplication_summary": history_summary[
                "deduplication_summary"
            ],

            "processing_summary": history_summary[
                "processing_summary"
            ],

            "topic_groups": [

                {
                    "topic": group["topic"],
                    "count": group["count"],
                    "sources": group["sources"],
                    "confidence": group["confidence"],
                    "method": group["method"],
                    "titles": [
                        item.get("title", "")
                        for item in group["interactions"]
                    ]
                }

                for group in topic_groups
            ],

            "interest_profiles": interest_profiles,

            "preference_summary": preference_results[
                "summary"
            ],

            "queries": queries,

            "candidate_recommendations": final_candidates,

            "retrieval_summary": retrieval_results[
                "summary"
            ],

            "filtering_summary": filtering_results[
                "summary"
            ],

            "removed_candidates": filtering_results[
                "removed_candidates"
            ],

            "context_summary": context_results[
                "summary"
            ],

            "context_rejected_candidates": context_results[
                "rejected_candidates"
            ],

            "diversity_summary": diversity_results[
                "summary"
            ],

            "diversity_rejected_candidates": diversity_results[
                "rejected_candidates"
            ]
        }

    # ==========================================
    # 4. Generate and persist recommendations
    # ==========================================

    def generate_and_store(
        self,
        user_identifier,
        reddit_credentials,
        youtube_credentials=None,
        trigger_type="manual"
    ):

        self.validate_identity(
            user_identifier,
            reddit_credentials
        )

        # --------------------------------------
        # Validate storage configuration
        # --------------------------------------

        storage_enabled = (
            os.getenv(
                "ENABLE_RECOMMENDATION_STORAGE",
                "false"
            ).lower() == "true"
        )

        allowed_user = os.getenv(
            "PERSISTENT_INTEREST_TEST_USER",
            ""
        ).strip()

        if (
            not storage_enabled
            or (trigger_type != "scheduled" and user_identifier != allowed_user
                and os.getenv("ENABLE_MULTI_USER_RECOMMENDATION_STORAGE", "false").lower() != "true")
        ):

            return {
                "success": False,
                "status": "storage_disabled",
                "error": "Recommendation storage is disabled."
            }

        # --------------------------------------
        # Validate trigger type
        # --------------------------------------

        if trigger_type not in (
            "manual",
            "scheduled"
        ):

            raise ValueError("Invalid trigger type")

        # --------------------------------------
        # Scheduled execution authorization
        # --------------------------------------

        if trigger_type == "scheduled":

            from app.services.scheduled_credential_service import (
                ScheduledCredentialService
            )

            ScheduledCredentialService.validate_configuration(
                user_identifier
            )

            history_verified = (
                os.getenv(
                    "SCHEDULED_HISTORY_VERIFIED",
                    "false"
                ).lower() == "true"
            )

            if not history_verified:

                return {
                    "success": False,
                    "status": "history_not_verified",
                    "error": (
                        "Historical account ownership "
                        "is not verified."
                    )
                }

            # Reload and verify credentials rather than
            # trusting credentials supplied by the caller.

            verified_credentials = (
                ScheduledCredentialService().load_credentials(
                    user_identifier
                )
            )

            reddit_credentials = verified_credentials[
                "reddit_credentials"
            ]

            youtube_credentials = verified_credentials["youtube_credentials"]

        # --------------------------------------
        # Initialize recommendation storage
        # --------------------------------------

        storage = RecommendationStorageService()

        run = storage.start_run(
            user_identifier=user_identifier,
            trigger_type=trigger_type
        )

        if run["status"] == "already_running":

            return {
                "success": False,
                "status": "already_running",
                "error": (
                    "Recommendation generation "
                    "is already running."
                )
            }

        run_id = run["run_id"]

        try:

            # ----------------------------------
            # Execute complete recommendation
            # pipeline
            # ----------------------------------

            result = self.generate(
                user_identifier=user_identifier,
                reddit_credentials=reddit_credentials,
                youtube_credentials=youtube_credentials,
                retrieve=True,
                rerank=True,
                filter_consumed=True,
                context=True,
                diversify=True,
                allow_persistence=True
            )

            # ----------------------------------
            # Handle unsuccessful generation
            # ----------------------------------

            if not result["success"]:

                storage.fail_run(
                    user_identifier=user_identifier,
                    run_id=run_id,
                    error_message=(
                        "No usable interaction history."
                    )
                )

                result["run_id"] = run_id

                return result

            recommendations = result[
                "candidate_recommendations"
            ]

            # ----------------------------------
            # Determine generation status
            # ----------------------------------

            status = "success"

            history_status = result[
                "history_summary"
            ].get("status")

            retrieval_status = result[
                "retrieval_summary"
            ].get("status")

            persistence_status = result[
                "persistent_interest_summary"
            ].get("status")

            if (
                history_status != "success"
                or retrieval_status not in {"success", "completed"}
                or persistence_status in (
                    "error",
                    "partial_success",
                    "empty_profiles"
                )
                or not recommendations
            ):

                status = "partial_success"

            # ----------------------------------
            # Store safe aggregate diagnostics
            # ----------------------------------

            diagnostics = {

                "history_status": history_status,

                "retrieval_status": retrieval_status,

                "persistence_status": persistence_status,

                "reddit_count": result[
                    "reddit_count"
                ],

                "youtube_count": result[
                    "youtube_count"
                ],

                "duplicates_removed": result[
                    "duplicates_removed"
                ],

                "live_interaction_count": result[
                    "live_interaction_count"
                ],

                "historical_interaction_count": result[
                    "historical_interaction_count"
                ],

                "filtering_status": result[
                    "filtering_summary"
                ].get("status"),

                "context_status": result[
                    "context_summary"
                ].get("status"),

                "diversity_status": result[
                    "diversity_summary"
                ].get("status"),

                "evaluation_summary": result.get(
                    "evaluation_summary",
                    {}
                ),

                "query_evaluation": result.get(
                    "query_evaluation",
                    {}
                ),
            }

            # Persist only dashboard fields, not raw interaction titles or tokens.
            diagnostics["dashboard_snapshot"] = {
                key: result[key] for key in (
                    "live_interaction_count", "historical_interaction_count",
                    "combined_interaction_count", "unique_interaction_count",
                    "duplicates_removed", "processed_interaction_count",
                    "reddit_count", "youtube_count", "preference_summary",
                    "persistent_interests_enabled", "personalization_mode",
                    "persistent_profile_count", "stored_interaction_count",
                    "deduplication_summary", "processing_summary",
                    "filtering_summary", "context_summary", "diversity_summary"
                ) if key in result
            }
            diagnostics["dashboard_snapshot"]["queries"] = [
                {"query": q.get("query", "")} for q in result["queries"]
            ]
            diagnostics["dashboard_snapshot"]["history_summary"] = {"status": history_status}
            diagnostics["dashboard_snapshot"]["retrieval_summary"] = {
                key: value for key, value in result["retrieval_summary"].items()
                if key != "searches"
            }

            # ----------------------------------
            # Atomically publish recommendations
            # ----------------------------------

            publication = storage.complete_run(

                user_identifier=user_identifier,

                run_id=run_id,

                recommendations=recommendations,

                personalization_mode=result[
                    "personalization_mode"
                ],

                interaction_count=result[
                    "processed_interaction_count"
                ],

                profile_count=len(
                    result["interest_profiles"]
                ),

                query_count=len(
                    result["queries"]
                ),

                diagnostics=diagnostics,

                status=status
            )

            # ----------------------------------
            # Attach storage results
            # ----------------------------------

            result["run_id"] = run_id

            result["storage_summary"] = publication

            result["recommendations_published"] = (
                publication["published"]
            )

            return result

        except Exception:

            logger.exception(
                "Personalized recommendation generation failed"
            )

            # ----------------------------------
            # Record failed generation
            # ----------------------------------

            try:

                storage.fail_run(

                    user_identifier=user_identifier,

                    run_id=run_id,

                    error_message=(
                        "Recommendation pipeline execution failed."
                    )
                )

            except Exception:

                logger.exception(
                    "Unable to update failed recommendation run"
                )

            return {

                "success": False,

                "status": "failed",

                "run_id": run_id,

                "error": (
                    "Unable to generate "
                    "personalized recommendations."
                )
            }
