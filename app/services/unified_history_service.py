import os

import logging

from app.services.reddit_service import RedditService
from app.services.youtube_service import YouTubeService

from app.services.historical_interaction_service import (
    HistoricalInteractionService
)

from app.services.interaction_deduplication import (
    deduplicate_interactions
)


logger = logging.getLogger(__name__)


DEFAULT_LIVE_LIMIT = 50
DEFAULT_HISTORY_LIMIT = 100

DEFAULT_PROCESSING_LIMIT = 250
MAX_PROCESSING_LIMIT = 250


class UnifiedHistoryService:

    @staticmethod
    def _prepare_interactions(
        interactions,
        source,
        origin,
        timestamp_basis
    ):

        prepared = []

        for interaction in interactions or []:

            if not isinstance(interaction, dict):
                continue

            item = dict(interaction)

            item["source"] = source
            item["history_origin"] = origin
            item["timestamp_basis"] = timestamp_basis

            item["title"] = item.get("title") or ""
            item["content"] = item.get("content") or ""
            item["url"] = item.get("url") or ""

            prepared.append(item)

        return prepared

    @staticmethod
    def _apply_processing_limit(
        interactions,
        processing_limit
    ):

        processing_limit = max(
            1,
            min(
                int(processing_limit),
                MAX_PROCESSING_LIMIT
            )
        )

        # Deduplication already sorts interactions
        # by timestamp, newest first.

        selected = interactions[:processing_limit]

        summary = {
            "input_count": len(interactions),

            "processing_limit": processing_limit,

            "processed_count": len(selected),

            "excluded_count": (
                len(interactions) - len(selected)
            ),

            "limit_applied": (
                len(interactions) > processing_limit
            ),

            "selection_method": "newest_first",

            "reddit_count": sum(
                item.get("source") == "reddit"
                for item in selected
            ),

            "youtube_count": sum(
                item.get("source") == "youtube"
                for item in selected
            ),

            "live_only_count": sum(
                set(item.get("history_origins", []))
                == {"live"}
                for item in selected
            ),

            "database_only_count": sum(
                set(item.get("history_origins", []))
                == {"database"}
                for item in selected
            ),

            "live_database_overlap_count": sum(
                "live" in item.get("history_origins", [])
                and
                "database" in item.get(
                    "history_origins", []
                )
                for item in selected
            )
        }

        return {
            "interactions": selected,
            "summary": summary
        }

    @staticmethod
    def prepare_history(
        interactions,
        processing_limit=DEFAULT_PROCESSING_LIMIT
    ):

        # Step 1: Canonical deduplication

        deduplication_result = (
            deduplicate_interactions(interactions)
        )

        unique_interactions = (
            deduplication_result["interactions"]
        )

        # Step 2: Apply processing limit

        processing_result = (
            UnifiedHistoryService._apply_processing_limit(
                unique_interactions,
                processing_limit
            )
        )

        return {
            "interactions": processing_result[
                "interactions"
            ],

            "unique_interactions": unique_interactions,

            "deduplication_summary": (
                deduplication_result["summary"]
            ),

            "processing_summary": (
                processing_result["summary"]
            )
        }

    def fetch_history(
        self,
        user_identifier,
        reddit_credentials,
        youtube_credentials=None,
        live_limit=DEFAULT_LIVE_LIMIT,
        history_limit=DEFAULT_HISTORY_LIMIT,
        processing_limit=DEFAULT_PROCESSING_LIMIT
    ):

        # --------------------------------------
        # 1. Validate existing user identity
        # --------------------------------------

        if not isinstance(user_identifier, str):

            raise ValueError(
                "Invalid user identifier."
            )

        if not user_identifier.strip():

            raise ValueError(
                "User identifier is required."
            )

        if user_identifier.strip().lower() == "youtube_user":

            raise ValueError(
                "Shared YouTube identity is not supported."
            )

        if not reddit_credentials:

            raise ValueError(
                "Reddit credentials are required."
            )

        reddit_username = (
            reddit_credentials.get("username")
            or reddit_credentials.get("reddit_username")
        )

        if reddit_username != user_identifier:

            raise ValueError(
                "Reddit identity does not match user identifier."
            )

        live_limit = max(
            1,
            min(int(live_limit), 50)
        )

        history_limit = max(
            1,
            min(int(history_limit), 250)
        )

        processing_limit = max(
            1,
            min(
                int(processing_limit),
                MAX_PROCESSING_LIMIT
            )
        )

        reddit_history = []
        youtube_history = []
        database_history = []

        errors = []

        source_status = {
            "reddit_live": "not_requested",
            "youtube_live": "not_connected",
            "database": "not_requested"
        }

        # --------------------------------------
        # 2. Fetch live Reddit interactions
        # --------------------------------------

        try:

            reddit_service = RedditService(
                reddit_credentials
            )

            raw_reddit = (
                reddit_service.fetch_history(
                    limit=live_limit
                ) or []
            )

            reddit_history = self._prepare_interactions(
                interactions=raw_reddit,
                source="reddit",
                origin="live",
                timestamp_basis="post_creation_proxy"
            )

            source_status["reddit_live"] = (
                "success"
                if reddit_history
                else "empty_or_unavailable"
            )

        except Exception:

            logger.exception(
                "Live Reddit history retrieval failed."
            )

            source_status["reddit_live"] = "error"

            errors.append("reddit_live_failed")

        # --------------------------------------
        # 3. Fetch live YouTube interactions
        # --------------------------------------

        if youtube_credentials:

            try:

                raw_youtube = (
                    YouTubeService.fetch_liked_videos(
                        youtube_credentials,
                        limit=live_limit
                    ) or []
                )

                youtube_history = (
                    self._prepare_interactions(
                        interactions=raw_youtube,
                        source="youtube",
                        origin="live",
                        timestamp_basis="playlist_added_at"
                    )
                )

                source_status["youtube_live"] = (
                    "success"
                    if youtube_history
                    else "empty"
                )

            except Exception:

                logger.exception(
                    "Live YouTube history retrieval failed."
                )

                source_status["youtube_live"] = "error"

                errors.append("youtube_live_failed")

        # --------------------------------------
        # 4. Fetch historical Neon interactions
        # --------------------------------------

        historical_summary = {}

        if user_identifier not in {x.strip() for x in os.getenv("VERIFIED_LEGACY_USERS", "").split(",") if x.strip()}:
            source_status["database"] = "disabled_unverified"
        else:
            try:

                historical_service = (
                    HistoricalInteractionService()
                )

                historical_result = (
                    historical_service.fetch_history(
                        user_identifier=user_identifier,
                        limit_per_source=history_limit
                    )
                )

                database_history = (
                    historical_result.get(
                        "interactions", []
                    ) or []
                )

                historical_summary = (
                    historical_result.get(
                        "summary", {}
                    )
                )

                source_status["database"] = (
                    historical_summary.get(
                        "status", "unknown"
                    )
                )

                if source_status["database"] != "success":

                    errors.append(
                        "database_history_failed"
                    )

            except Exception:

                logger.exception(
                    "Historical data retrieval failed."
                )

                source_status["database"] = "error"

                errors.append(
                    "database_history_failed"
                )

        # --------------------------------------
        # 5. Merge all retrieved interactions
        # --------------------------------------

        combined_history = (
            reddit_history
            + youtube_history
            + database_history
        )

        historical_reddit_count = sum(
            item.get("source") == "reddit"
            for item in database_history
        )

        historical_youtube_count = sum(
            item.get("source") == "youtube"
            for item in database_history
        )

        # --------------------------------------
        # 6. Deduplicate and limit interactions
        # --------------------------------------

        prepared_history = self.prepare_history(
            interactions=combined_history,
            processing_limit=processing_limit
        )

        final_history = prepared_history[
            "interactions"
        ]

        unique_history = prepared_history[
            "unique_interactions"
        ]

        deduplication_summary = prepared_history[
            "deduplication_summary"
        ]

        processing_summary = prepared_history[
            "processing_summary"
        ]

        # --------------------------------------
        # 7. Determine retrieval status
        # --------------------------------------

        if not final_history:

            status = "no_data"

        elif errors or (
            source_status["reddit_live"]
            == "empty_or_unavailable"
        ):

            status = "partial_success"

        else:

            status = "success"

        # --------------------------------------
        # 8. Build diagnostic summary
        # --------------------------------------

        summary = {

            "status": status,

            "live_reddit_count": len(
                reddit_history
            ),

            "live_youtube_count": len(
                youtube_history
            ),

            "total_live_count": (
                len(reddit_history)
                + len(youtube_history)
            ),

            "historical_reddit_count": (
                historical_reddit_count
            ),

            "historical_youtube_count": (
                historical_youtube_count
            ),

            "total_historical_count": len(
                database_history
            ),

            "combined_count": len(
                combined_history
            ),

            "unique_count": len(
                unique_history
            ),

            "duplicates_removed": (
                deduplication_summary[
                    "duplicates_removed"
                ]
            ),

            "processed_count": len(
                final_history
            ),

            "excluded_by_processing_limit": (
                processing_summary[
                    "excluded_count"
                ]
            ),

            "reddit_count": (
                processing_summary["reddit_count"]
            ),

            "youtube_count": (
                processing_summary["youtube_count"]
            ),

            "live_limit_per_source": live_limit,

            "history_limit_per_source": (
                history_limit
            ),

            "processing_limit": processing_limit,

            "deduplication_applied": True,

            "source_status": source_status,

            "errors": errors,

            "historical_summary": (
                historical_summary
            ),

            "deduplication_summary": (
                deduplication_summary
            ),

            "processing_summary": (
                processing_summary
            )
        }

        return {

            "interactions": final_history,

            "unique_interactions": unique_history,

            "summary": summary
        }
